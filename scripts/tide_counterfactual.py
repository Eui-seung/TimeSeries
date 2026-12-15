"""TiDE 반사실(counterfactual) 기준선으로 극한기후 충격·회복 분석

하는 일
    1) prep      : 시간대 모델 입력을 TiDE 학습용 패널로 변환 (after_24 -> h23_24 합침, 정수 시점, 가리기, 이벤트 표)
    2) train     : TiDE 학습 (2014~2023 학습, 2024 검증/early stopping). seed 여러 개
    3) predict   : 이벤트 시작 직전 시점에서 이벤트+회복 구간 예측, placebo(정상일) 예측
    4) evaluate  : 충격 크기·회복 시간·placebo 정확도/coverage 계산, 결과 표 저장
    5) plot      : 결과 그림 저장

설계 원칙 (대화에서 정한 것)
    - 기준선 모델이므로 날씨·특보 변수(temp, rain_mm, alert_*)는 읽지도 않는다. 넣으면 충격이 예측에 흡수된다.
    - 이벤트·회복 구간과 covid 등 가리기 기간은 손실에서 뺀다(available_mask=0). 데이터는 지우지 않는다.
    - 코로나 이후 수준 변화는 post_covid 계단 더미(2022-05-01~)로 넣는다.
    - 예측 시점(origin)은 이벤트 시작일의 첫 시간대. 입력은 그 직전까지만 쓴다(누수 없음).
    - 예측 길이 = 이벤트 길이(최대 MAX_EVENT_DAYS일로 자름) + 회복 관찰 m일. m은 미리 고정하고 1/2/3일 민감도를 낸다.
      모델은 최대 길이 H로 한 번 학습하고 이벤트별로 잘라 쓴다.
    - 예측구간은 MQLoss(80%, 95%). placebo(정상일 가짜 이벤트)로 coverage와 위양성률을 확인한다.
      placebo는 실제 이벤트와 같은 조건으로 뽑는다: 길이는 이벤트 길이 분포에서 뽑고, 입력 창은 코로나 등 가리기만 없으면 되고
      (이전 이벤트는 허용, 실제 이벤트와 같음), 확인 구간(가짜 이벤트 + 회복 m일)에 이벤트·가리기·명절이 없어야 한다.
      역 x 월마다 따로 뽑아 여름 정상일도 확보한다.
    - 이벤트마다 같은 역(부족하면 같은 역 유형)·비슷한 시기(연중 ±30일)의 정상일과 짝지어,
      같은 길이에서의 위양성률·오차율·누적 차이 분포와 비교한다. 이벤트 직전 7일 적합도도 따로 잰다.
    - 코로나 기간(또는 다른 가리기)이 입력·예측 구간에 걸리는 이벤트는 주 분석에서 제외한다.
    - 2025(test)는 --stage predict --use-test로 2025 창만 따로 예측한다(한 번만, *_test2025 파일).
      2025 정상일도 같은 규칙으로 뽑아 처음 보는 해의 성능을 재고, 2025 이벤트는 2025 정상일과 짝지어 비교한다.

입력
    data/processed/model_input_53_hourly.csv.gz (또는 저장소 루트의 model_input_53_hourly.csv)
    results/extreme_event_episodes.csv (없으면 scripts/count_extreme_events.py로 만든다)
출력
    results/tide/   표(csv), run_config.json, summary.txt, 예측(csv.gz)
    figures/tide/   그림(png)
    models/tide/    학습된 모델 (seed별)
    data/interim/tide/  중간 파일(panel.parquet 등, git 제외)

실행 (저장소 루트에서)
    python scripts/tide_counterfactual.py --stage all            # 전체
    python scripts/tide_counterfactual.py --stage all --quick    # 6개 역·짧은 학습으로 코드 점검
    python scripts/tide_counterfactual.py --stage predict --use-test   # 마지막에 2025만 예측 (한 번만)
    python scripts/tide_counterfactual.py --stage evaluate             # 2025 예측 파일이 있으면 2025 결과도 냄
    python scripts/tide_counterfactual.py --stage plot
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"

# ============================================================== 설정
BINS = ["before_06"] + [f"h{h:02d}_{h + 1:02d}" for h in range(6, 24)]  # 19개 (after_24는 h23_24에 합침)
NB = len(BINS)
BASE_DATE = pd.Timestamp("2014-01-01")

MASK_COLS = ["covid", "mers", "strike", "rally_cityhall", "alert_unknown", "mask_nowon", "mask_chungmuro"]
CAL_COLS = ["holiday", "labor_day", "myeongjeol_pm2", "summer_vacation"]
STEP_COLS = ["fare_2015", "fare_2023", "fare_2025", "climate_card",
             "sillim_line", "sinbundang_ext", "uisin_line", "line9_phase2", "ddp_open", "lotte_world_mall"]
DOW = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
POST_COVID_START = pd.Timestamp("2022-05-01")

# 분석 단위 = 주의보 기준 에피소드. 그 안에서 경보 기준에 도달했으면 '경보급', 아니면 '주의보급'.
# (경보 구간은 주의보 구간 안에 들어 있으므로, 경보 시작 시점에서 예측하면 입력에 이미 폭염·호우가 섞인다.)
# 폭염 중대경보는 1건뿐이라 경보급에 합친다. 대설·한파 세부 기준은 학습 가리기에만 쓴다.
ANALYSIS_TYPES = ["폭염", "한파", "호우"]
LABELS = ["폭염 주의보급", "폭염 경보급", "한파 주의보급", "호우 주의보급", "호우 경보급"]

DEFAULT_CFG = dict(
    train_end="2023-12-31", valid_start="2024-01-01", valid_end="2024-12-31", test_start="2025-01-01",
    input_days=28,             # 입력 길이 28일 = 532스텝 (주간 주기 4번)
    max_event_days=7,          # 이벤트 길이 상한 (넘으면 잘라서 분석, long_event 표시)
    recovery_days=[1, 2, 3],   # 회복 관찰 기간 m 민감도
    main_recovery_days=2,      # 주 분석의 m
    levels=[80, 95],
    # TiDE 하이퍼파라미터
    hidden_size=256, decoder_output_dim=16, temporal_decoder_dim=64,
    num_encoder_layers=2, num_decoder_layers=2, temporal_width=4, dropout=0.2, layernorm=True,
    learning_rate=1e-3, max_steps=3000, val_check_steps=100, early_stop_patience_steps=5,
    batch_size=32, windows_batch_size=256, inference_windows_batch_size=1024, scaler_type="robust",
    seeds=[1, 2, 3],
    # 충격·회복 판정
    shock_consec_bins=2,       # 95% 구간 아래로 2시간대 연속이면 '충격 있음'
    recovery_consec_bins=6,    # 95% 구간 안에 6시간대 연속 들어오면 '회복'
    # placebo (정상일 가짜 이벤트)
    # 역 x 기간 x 월마다 뽑는 수. 월마다 따로 뽑아 여름(7~8월) 정상일도 확보한다.
    placebo_per_station_month={"train": 6, "validation": 3, "test": 3},
    placebo_match_doy_days=30,   # 이벤트와 짝지을 정상일: 연중 날짜 ±30일
    placebo_match_min_n=20,      # 같은 역 짝이 이보다 적으면 같은 역 유형(group)의 짝을 쓴다 (p값이 0.05 아래로 가려면 19개 이상)
    pre_event_days=7,            # 이벤트 직전 적합도: 이벤트 시작 7일 전에서 예측해 직전 7일과 비교
    bootstrap_iter=1000,
    stations=None,             # None = 53개 전부
    predict_chunk=1500,        # predict 한 번에 넣을 창 수
)
QUICK_OVERRIDE = dict(input_days=7, max_event_days=3, recovery_days=[1, 2], main_recovery_days=1,
                      hidden_size=64, max_steps=60, val_check_steps=20, early_stop_patience_steps=2,
                      seeds=[1], placebo_per_station_month={"train": 2, "validation": 1, "test": 1},
                      placebo_match_min_n=3, pre_event_days=3, bootstrap_iter=100, stations=6)


def paths(quick: bool) -> dict:
    sfx = "_quick" if quick else ""
    p = dict(res=ROOT / "results" / f"tide{sfx}", fig=ROOT / "figures" / f"tide{sfx}",
             model=ROOT / "models" / f"tide{sfx}", cache=ROOT / "data" / "interim" / f"tide{sfx}")
    for v in p.values():
        v.mkdir(parents=True, exist_ok=True)
    return p


def horizon(cfg) -> int:
    return (cfg["max_event_days"] + max(cfg["recovery_days"])) * NB


def input_size(cfg) -> int:
    return cfg["input_days"] * NB


def ds_to_clock(ds) -> pd.DatetimeIndex:
    """정수 시점 -> 시간대가 끝나는 시각 (before_06=06시, h23_24=24시)."""
    ds = np.asarray(ds)
    return BASE_DATE + pd.to_timedelta(ds // NB, unit="D") + pd.to_timedelta(6 + ds % NB, unit="h")


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ============================================================== 1) prep
def stage_prep(cfg, P):
    src = ROOT / "model_input_53_hourly.csv"
    if not src.exists():
        src = PROC / "model_input_53_hourly.csv.gz"
    cols = (["station", "date", "time_bin", "total", "group", "type_kr", "day_of_week"]
            + MASK_COLS + CAL_COLS + STEP_COLS)  # 날씨·특보 열은 읽지 않는다
    log(f"read {src.name}")
    df = pd.read_csv(src, usecols=cols)
    df["date"] = pd.to_datetime(df["date"])

    stations = sorted(df["station"].unique())
    if cfg["stations"]:
        stations = stations[: cfg["stations"]]
        df = df[df["station"].isin(stations)]

    # after_24 -> h23_24 (2021년은 원자료에서 이미 합쳐져 있고 after_24 행이 없다)
    a24 = df.loc[df["time_bin"] == "after_24", ["station", "date", "total"]].rename(columns={"total": "t24"})
    df = df[df["time_bin"] != "after_24"].merge(a24, on=["station", "date"], how="left")
    m = df["time_bin"] == "h23_24"
    df.loc[m, "total"] = df.loc[m, "total"] + df.loc[m, "t24"].fillna(0)
    df = df.drop(columns="t24")

    df["bin_idx"] = df["time_bin"].map({b: i for i, b in enumerate(BINS)}).astype(int)
    df["ds"] = ((df["date"] - BASE_DATE).dt.days * NB + df["bin_idx"]).astype(int)
    df = df.sort_values(["station", "ds"]).reset_index(drop=True)
    T = df["ds"].max() + 1
    S = len(stations)
    assert len(df) == S * T, f"패널이 완전하지 않음: {len(df)} != {S}x{T}"

    # 타깃과 가리기
    df["y"] = np.log1p(df["total"].astype("float64"))
    df["nonweather_mask"] = (df[MASK_COLS].fillna(0).max(axis=1) > 0).astype(np.int8)
    df["zero_mask"] = (df["total"] <= 0).astype(np.int8)  # 남은 0값(자료 오류로 보임)

    # 미래에도 아는 변수 (futr_exog)
    for i, b in enumerate(BINS):
        df[f"bin_{i:02d}"] = (df["bin_idx"] == i).astype(np.float32)
    for i, d in enumerate(DOW):
        df[f"dow_{i}"] = (df["day_of_week"] == d).astype(np.float32)
    doy = df["date"].dt.day_of_year.values
    df["doy_sin"] = np.sin(2 * np.pi * doy / 365.25).astype(np.float32)
    df["doy_cos"] = np.cos(2 * np.pi * doy / 365.25).astype(np.float32)
    df["post_covid"] = (df["date"] >= POST_COVID_START).astype(np.float32)
    futr = ([f"bin_{i:02d}" for i in range(NB)] + [f"dow_{i}" for i in range(7)]
            + CAL_COLS + STEP_COLS + ["post_covid", "nonweather_mask", "doy_sin", "doy_cos"])
    # nonweather_mask를 입력에도 주는 이유: 입력 창에 코로나 기간이 섞일 때 모델이 그 구간을 비정상으로 알게 함.
    # 이벤트 가리기는 futr_exog로 주지 않는다(주면 '이벤트 중'이라는 정보가 새어 충격이 흡수됨).
    df[futr] = df[futr].fillna(0).astype(np.float32)

    # 역 고정 변수 (stat_exog)
    st = df.drop_duplicates("station")[["station", "group", "type_kr"]].reset_index(drop=True)
    stat = pd.get_dummies(st[["group", "type_kr"]], prefix=["grp", "typ"]).astype(np.float32)
    stat.columns = [c.replace(" ", "_").replace("&", "and") for c in stat.columns]
    static_df = pd.concat([st[["station"]].rename(columns={"station": "unique_id"}), stat], axis=1)

    # 이벤트 표와 이벤트 가리기
    ev = load_events(stations)
    ev = events_to_ds(ev, T)
    ev_mask = np.zeros((S, T), dtype=np.int8)
    sidx = {s: i for i, s in enumerate(stations)}
    rec_max = max(cfg["recovery_days"]) * NB
    for s, o, e in zip(ev["station"], ev["origin_ds"], ev["end_ds"]):
        ev_mask[sidx[s], o: min(T, e + 1 + rec_max)] = 1  # 이벤트 + 회복 관찰 구간
    df["event_mask"] = ev_mask.reshape(-1)
    df["available_mask"] = (1 - ((df["nonweather_mask"] + df["zero_mask"] + df["event_mask"]) > 0)).astype(np.float32)

    ev = flag_events(ev, df, cfg, stations, T)

    keep = ["station", "ds", "date", "time_bin", "bin_idx", "total", "y", "available_mask",
            "zero_mask", "event_mask", "group", "type_kr"] + futr  # nonweather_mask는 futr에 포함
    df[keep].to_parquet(P["cache"] / "panel.parquet", index=False)
    static_df.to_parquet(P["cache"] / "static.parquet", index=False)
    ev.to_csv(P["res"] / "event_list_used.csv", index=False, encoding="utf-8-sig")

    meta = dict(stations=stations, T=int(T), futr_exog=futr, stat_exog=list(stat.columns),
                rows=int(len(df)),
                available_ratio_train=float(df.loc[df["date"] <= cfg["train_end"], "available_mask"].mean()),
                masked_by_nonweather=float(df["nonweather_mask"].mean()),
                masked_by_event=float(df["event_mask"].mean()),
                masked_by_zero=float(df["zero_mask"].mean()),
                events_total=int(len(ev)),
                events_analysis=int(ev["analysis"].sum()),
                events_included_main=int(ev["include_main"].sum()))
    (P["cache"] / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    log(f"prep done: {S} stations x {T} steps, events {len(ev)} (main {meta['events_included_main']})")
    log(f"available_mask train ratio {meta['available_ratio_train']:.3f}")


def load_events(stations) -> pd.DataFrame:
    f = ROOT / "results" / "extreme_event_episodes.csv"
    if not f.exists():
        log("extreme_event_episodes.csv 없음 -> count_extreme_events.py 실행")
        sys.path.insert(0, str(ROOT / "scripts"))
        import count_extreme_events
        count_extreme_events.main()
    ev = pd.read_csv(f)
    return ev[ev["station"].isin(stations)].reset_index(drop=True)


def events_to_ds(ev: pd.DataFrame, T: int) -> pd.DataFrame:
    """이벤트 시작·끝을 정수 시점으로. origin = 시작일(운행일)의 첫 시간대."""
    ev = ev.copy()
    s = pd.to_datetime(ev["start"])
    e = pd.to_datetime(ev["end"])
    hourly = ev["unit"] == "hour"
    # 일 단위: 시작일 첫 시간대 ~ 종료일 마지막 시간대
    start_day = s.dt.normalize()
    end_ds_daily = ((e.dt.normalize() - BASE_DATE).dt.days * NB + NB - 1)
    # 시간 단위(호우): 시각 t(구간 끝 시각) -> 운행일과 시간대. 02~05시는 전날 운행일의 마지막 시간대로 둔다
    svc_s = (s - pd.Timedelta(hours=6)).dt.normalize()
    svc_e = (e - pd.Timedelta(hours=6)).dt.normalize()
    bin_e = ((e - svc_e) / pd.Timedelta(hours=1) - 6).clip(0, NB - 1).astype(int)
    start_day = start_day.where(~hourly, svc_s)
    ev["origin_ds"] = ((start_day - BASE_DATE).dt.days * NB).astype(int)
    end_ds_hourly = (svc_e - BASE_DATE).dt.days * NB + bin_e
    ev["end_ds"] = np.where(hourly, end_ds_hourly, end_ds_daily).astype(int)
    ev["end_ds"] = ev["end_ds"].clip(upper=T - 1)
    ev["origin_date"] = start_day.dt.date.astype(str)
    return ev


def flag_events(ev, df, cfg, stations, T) -> pd.DataFrame:
    """분석 포함·제외 표시."""
    S = len(stations)
    sidx = {s: i for i, s in enumerate(stations)}
    nonw = ((df["nonweather_mask"].values > 0) | (df["zero_mask"].values > 0)).reshape(S, T)
    evm = (df["event_mask"].values > 0).reshape(S, T)
    myj = (df["myeongjeol_pm2"].values > 0).reshape(S, T)
    hol = (df["holiday"].values > 0).reshape(S, T)
    I, H, L_max = input_size(cfg), horizon(cfg), cfg["max_event_days"] * NB
    rec = cfg["main_recovery_days"] * NB

    ev = ev.copy()
    ev["analysis"] = ev["event_type"].isin(ANALYSIS_TYPES) & (ev["level"] == "주의보")
    # 주의보 에피소드가 경보 에피소드와 겹치면 경보급
    ev["reached_warning"] = False
    for (st, et), g in ev.groupby(["station", "event_type"]):
        w = g[g["level"].isin(["경보", "중대경보"])]
        if w.empty:
            continue
        for idx in g.index[g["level"] == "주의보"]:
            o, e = ev.at[idx, "origin_ds"], ev.at[idx, "end_ds"]
            ev.at[idx, "reached_warning"] = bool(((w["origin_ds"] <= e) & (w["end_ds"] >= o)).any())
    ev["label"] = np.where(ev["analysis"],
                           ev["event_type"] + np.where(ev["reached_warning"], " 경보급", " 주의보급"), "")
    ev["event_steps"] = (ev["end_ds"] - ev["origin_ds"] + 1).astype(int)
    ev["long_event"] = ev["event_steps"] > L_max
    ev["event_steps_used"] = ev["event_steps"].clip(upper=L_max)
    yr = pd.to_datetime(ev["origin_date"]).dt.year
    ev["split"] = np.where(yr <= 2023, "train", np.where(yr == 2024, "validation", "test"))
    ev["period"] = np.where(pd.to_datetime(ev["origin_date"]) < pd.Timestamp("2020-02-01"), "pre_covid",
                            np.where(pd.to_datetime(ev["origin_date"]) >= POST_COVID_START, "post_covid", "covid"))

    no_hist, masked_in, masked_out, prior, compound, myj_l, hol_l = [], [], [], [], [], [], []
    by_station = {s: g for s, g in ev.groupby("station")}
    for r in ev.itertuples():
        i, o = sidx[r.station], r.origin_ds
        a, b = o - I, min(T, o + r.event_steps_used + rec)
        no_hist.append(a < 0)
        masked_in.append(bool(nonw[i, max(a, 0):o].any()))
        masked_out.append(bool(nonw[i, o:b].any()))
        prior.append(bool(evm[i, max(a, 0):o].any()))
        myj_l.append(bool(myj[i, o:b].any()))
        hol_l.append(bool(hol[i, o:b].any()))
        g = by_station[r.station]
        ov = g[(g["event_type"] != r.event_type) & (g["origin_ds"] < b) & (g["end_ds"] >= o)]
        compound.append(len(ov) > 0)
    ev["excl_no_history"] = no_hist
    ev["excl_masked_input"] = masked_in      # 입력 창에 코로나 등 가리기 기간
    ev["excl_masked_horizon"] = masked_out   # 이벤트·회복 구간에 가리기 기간
    ev["flag_prior_event_in_input"] = prior  # 입력 창에 다른 이벤트(가린 구간) 포함 -> 표시만
    ev["flag_compound"] = compound           # 다른 종류 이벤트와 겹침 -> 표시만
    ev["excl_myeongjeol"] = myj_l            # 설·추석 +-2일과 겹침 -> 명절 효과와 섞이므로 제외
    ev["flag_holiday"] = hol_l               # 공휴일과 겹침 -> 표시만 (holiday는 futr_exog로 들어감)
    ok = (ev["analysis"] & ~ev["excl_no_history"] & ~ev["excl_masked_input"]
          & ~ev["excl_masked_horizon"] & ~ev["excl_myeongjeol"])
    ev["include_main"] = ok & (ev["split"] != "test")
    ev["include_test"] = ok & (ev["split"] == "test")
    return ev


# ============================================================== 2) train
def build_model(cfg, meta, seed, accelerator):
    from neuralforecast.losses.pytorch import MQLoss
    from neuralforecast.models import TiDE
    return TiDE(
        h=horizon(cfg), input_size=input_size(cfg),
        futr_exog_list=meta["futr_exog"], stat_exog_list=meta["stat_exog"], hist_exog_list=None,
        loss=MQLoss(level=cfg["levels"]), valid_loss=MQLoss(level=cfg["levels"]),
        hidden_size=cfg["hidden_size"], decoder_output_dim=cfg["decoder_output_dim"],
        temporal_decoder_dim=cfg["temporal_decoder_dim"], num_encoder_layers=cfg["num_encoder_layers"],
        num_decoder_layers=cfg["num_decoder_layers"], temporal_width=cfg["temporal_width"],
        dropout=cfg["dropout"], layernorm=cfg["layernorm"],
        learning_rate=cfg["learning_rate"], max_steps=cfg["max_steps"],
        val_check_steps=cfg["val_check_steps"], early_stop_patience_steps=cfg["early_stop_patience_steps"],
        batch_size=cfg["batch_size"], windows_batch_size=cfg["windows_batch_size"],
        inference_windows_batch_size=cfg["inference_windows_batch_size"],
        scaler_type=cfg["scaler_type"], random_seed=seed,
        # 창 시작을 하루 단위(19스텝)로: 학습·검증 창이 모두 '하루 첫 시간대'에서 시작해 이벤트 예측 시점과 같아지고,
        # 검증 창 수가 1/19로 줄어든다 (step_size=1이면 2024 검증만 53 x 약 7천 창).
        step_size=NB,
        # 입력의 50% 미만만 관측 가능한 창(대부분 가려진 창)은 학습에서 뺀다: 정규화 통계가 망가지는 것을 막음.
        # 예측 구간은 10% 이상 관측 가능해야 손실에 들어간다.
        training_data_availability_threshold=[0.5, 0.1],
        accelerator=accelerator, enable_progress_bar=True, logger=False, enable_checkpointing=False,
    )


def stage_train(cfg, P, accelerator):
    from neuralforecast import NeuralForecast
    meta = json.loads((P["cache"] / "meta.json").read_text(encoding="utf-8"))
    panel = pd.read_parquet(P["cache"] / "panel.parquet")
    static_df = pd.read_parquet(P["cache"] / "static.parquet")
    tr = panel[panel["date"] <= pd.Timestamp(cfg["valid_end"])]
    df = tr[["station", "ds", "y", "available_mask"] + meta["futr_exog"]].rename(columns={"station": "unique_id"})
    val_size = int((pd.Timestamp(cfg["valid_end"]) - pd.Timestamp(cfg["valid_start"])).days + 1) * NB
    log(f"train rows {len(df):,}, val_size {val_size} steps (2024), H={horizon(cfg)}, input={input_size(cfg)}")

    curves, info = [], []
    for seed in cfg["seeds"]:
        t0 = time.time()
        model = build_model(cfg, meta, seed, accelerator)
        nf = NeuralForecast(models=[model], freq=1)
        nf.fit(df=df, static_df=static_df, val_size=val_size)
        el = time.time() - t0
        m = nf.models[0]
        for step, loss in getattr(m, "train_trajectories", []):
            curves.append(dict(seed=seed, step=int(step), kind="train", loss=float(loss)))
        for step, loss in getattr(m, "valid_trajectories", []):
            curves.append(dict(seed=seed, step=int(step), kind="valid", loss=float(loss)))
        nf.save(path=str(P["model"] / f"seed{seed}"), overwrite=True, save_dataset=False)
        vt = [l for _, l in getattr(m, "valid_trajectories", [])]
        info.append(dict(seed=seed, seconds=round(el, 1), best_valid_loss=float(min(vt)) if vt else None,
                         steps_run=int(max([s for s, _ in getattr(m, "train_trajectories", [(0, 0)])]))))
        log(f"seed {seed} done in {el / 60:.1f} min, best valid {info[-1]['best_valid_loss']}")
    pd.DataFrame(curves).to_csv(P["res"] / "training_curves.csv", index=False)
    pd.DataFrame(info).to_csv(P["res"] / "training_info.csv", index=False)


# ============================================================== 3) predict
def make_placebo(panel, cfg, meta, ev, rng, splits=("validation", "train"), id_start=1) -> pd.DataFrame:
    """정상일 가짜 이벤트. 실제 이벤트와 같은 조건으로 뽑는다.

    - 길이: 주 분석 이벤트의 길이(event_steps_used) 분포에서 뽑는다 (1일로 고정하면 긴 이벤트와 비교가 불공정).
    - 입력 창: 코로나 등 가리기·0값만 없으면 된다. 이전 이벤트는 허용 (실제 이벤트도 대부분 입력에 이전 이벤트가 있음).
    - 확인 구간 = 가짜 이벤트 + 회복 m일(주 분석 m): 이벤트·회복 가리기, 코로나 등 가리기, 0값, 설·추석 ±2일이 없어야 한다.
      (실제 이벤트도 명절과 겹치면 제외한다. 확인 구간 뒤의 예측은 평가에 쓰지 않는다.)
    - 역 x 기간(train/validation/test) x 월마다 placebo_per_station_month개씩: 여름 정상일을 확보하기 위함.
    - splits: 뽑을 기간. 2025 test 정상일은 --use-test 때만 따로 뽑는다(splits=("test",)).
    """
    stations, T = meta["stations"], meta["T"]
    S = len(stations)
    I, H = input_size(cfg), horizon(cfg)
    rec = cfg["main_recovery_days"] * NB
    nonw = ((panel["nonweather_mask"].values > 0) | (panel["zero_mask"].values > 0)).reshape(S, T)
    bad_out = (nonw | (panel["event_mask"].values > 0).reshape(S, T)
               | (panel["myeongjeol_pm2"].values > 0).reshape(S, T))

    def csum(b):  # 누적합으로 구간 안 bad 여부를 빠르게 계산
        return np.concatenate([np.zeros((S, 1), dtype=np.int64), np.cumsum(b, axis=1)], axis=1)

    cs_in, cs_out = csum(nonw), csum(bad_out)
    lengths = ev.loc[ev["include_main"], "event_steps_used"].astype(int).values
    if len(lengths) == 0:
        lengths = np.array([NB])
    days = np.arange(T // NB)
    origins = days * NB
    dates = BASE_DATE + pd.to_timedelta(days, unit="D")
    months = dates.month.values
    periods = {
        "validation": (dates >= pd.Timestamp(cfg["valid_start"])) & (dates <= pd.Timestamp(cfg["valid_end"])),
        "train": ((dates >= pd.Timestamp("2015-01-01")) & (dates < pd.Timestamp("2020-02-01")))
                 | ((dates >= POST_COVID_START) & (dates <= pd.Timestamp(cfg["train_end"]))),
        "test": dates >= pd.Timestamp(cfg["test_start"]),
    }
    # 예전 run_config에 test 개수가 없을 수 있어 기본값으로 채운다
    quota = {**DEFAULT_CFG["placebo_per_station_month"], **cfg["placebo_per_station_month"]}
    rows = []
    for split in splits:
        sel = periods[split]
        base = sel & (origins - I >= 0) & (origins + H <= T)
        cand_all, mon_all = origins[base], months[base]
        for i, s in enumerate(stations):
            L = rng.choice(lengths, size=len(cand_all))           # 후보마다 길이를 먼저 뽑고 그 길이로 깨끗한지 본다
            C = np.minimum(L + rec, H)
            ok = (cs_in[i, cand_all] - cs_in[i, cand_all - I]) == 0
            ok &= (cs_out[i, cand_all + C] - cs_out[i, cand_all]) == 0
            for mth in range(1, 13):
                idx = np.flatnonzero(ok & (mon_all == mth))
                if len(idx) == 0:
                    continue
                for j in rng.choice(idx, size=min(quota[split], len(idx)), replace=False):
                    rows.append(dict(station=s, origin_ds=int(cand_all[j]), split=split, month=mth,
                                     event_steps_used=int(L[j]), check_steps=int(C[j])))
    pl = pd.DataFrame(rows)
    pl["placebo_id"] = np.arange(id_start, id_start + len(pl))
    pl["end_ds"] = pl["origin_ds"] + pl["event_steps_used"] - 1
    pl["origin_date"] = (BASE_DATE + pd.to_timedelta(pl["origin_ds"] // NB, unit="D")).dt.date.astype(str)
    return pl


def make_pre_windows(panel, cfg, meta, evw) -> pd.DataFrame:
    """이벤트 직전 적합도용 창: 이벤트 시작 pre_event_days일 전에서 예측해, 이벤트 직전 그 기간을 실제와 비교한다.
    이 기간에 코로나 등 가리기가 있으면 pre_clean=False, 다른 이벤트(또는 그 회복 구간)가 있으면 pre_has_event=True."""
    stations, T = meta["stations"], meta["T"]
    S = len(stations)
    sidx = {s: i for i, s in enumerate(stations)}
    I, P_ = input_size(cfg), cfg["pre_event_days"] * NB
    nonw = ((panel["nonweather_mask"].values > 0) | (panel["zero_mask"].values > 0)).reshape(S, T)
    evm = (panel["event_mask"].values > 0).reshape(S, T)
    rows = []
    for r in evw.itertuples():
        o = int(r.origin_ds) - P_
        if o - I < 0:
            continue
        i = sidx[r.station]
        rows.append(dict(event_id=int(r.event_id), station=r.station, origin_ds=o, event_steps_used=P_,
                         check_steps=P_, pre_clean=not bool(nonw[i, o - I: o + P_].any()),
                         # 자기 이벤트의 가리기는 origin부터 시작하므로 [o, o+P_)에는 들어오지 않는다
                         pre_has_event=bool(evm[i, o: o + P_].any())))
    return pd.DataFrame(rows)


def predict_windows(nf_list, windows: pd.DataFrame, panel, static_df, cfg, meta) -> pd.DataFrame:
    """windows: key, station, origin_ds. seed별 예측의 분위수를 평균(로그 공간)해서 반환."""
    I, H, T = input_size(cfg), horizon(cfg), meta["T"]
    sidx = {s: i for i, s in enumerate(meta["stations"])}
    futr = meta["futr_exog"]
    y = panel["y"].values
    # 예측 입력의 available_mask: 이벤트 가리기는 빼고 코로나 등 가리기·0값만 적용.
    # neuralforecast는 이 마스크로 입력 정규화 통계를 내는데, 입력 창 대부분이 이전 폭염 구간이면
    # 통계가 망가져 예측이 터진다. 입력 값은 실제 관측이므로 정규화에 써도 된다(학습 손실 가리기와는 별개).
    am = (1 - ((panel["nonweather_mask"].values > 0) | (panel["zero_mask"].values > 0))).astype(np.float32)
    F = panel[futr].values.astype(np.float32)
    st_static = static_df.set_index("unique_id")

    out = []
    for c0 in range(0, len(windows), cfg["predict_chunk"]):
        w = windows.iloc[c0: c0 + cfg["predict_chunk"]]
        hist_idx, fut_idx, hk, fk = [], [], [], []
        for r in w.itertuples():
            base = sidx[r.station] * T
            hist_idx.append(base + np.arange(r.origin_ds - I, r.origin_ds))
            fut_idx.append(base + np.arange(r.origin_ds, min(T, r.origin_ds + H)))
            hk.append(np.repeat(r.key, I))
            fk.append(np.repeat(r.key, len(fut_idx[-1])))
        hi, fi = np.concatenate(hist_idx), np.concatenate(fut_idx)
        hist = pd.DataFrame(F[hi], columns=futr)
        hist.insert(0, "unique_id", np.concatenate(hk))
        hist.insert(1, "ds", panel["ds"].values[hi])
        hist.insert(2, "y", y[hi])
        hist.insert(3, "available_mask", am[hi])
        fut = pd.DataFrame(F[fi], columns=futr)
        fut.insert(0, "unique_id", np.concatenate(fk))
        fut.insert(1, "ds", panel["ds"].values[fi])
        stat = st_static.loc[w["station"].values].reset_index(drop=True)
        stat.insert(0, "unique_id", w["key"].values)

        preds = []
        for nf in nf_list:
            p = nf.predict(df=hist, static_df=stat, futr_df=fut)
            p = p.reset_index() if "unique_id" not in p.columns else p
            preds.append(p)
        qcols = [c for c in preds[0].columns if c.startswith("TiDE")]
        stack = np.stack([p[qcols].values for p in preds])        # seed x rows x q
        ens = preds[0][["unique_id", "ds"]].copy()
        ens[qcols] = stack.mean(axis=0)
        ens["median_seed_sd"] = stack[:, :, qcols.index(median_col(qcols))].std(axis=0) if len(preds) > 1 else 0.0
        out.append(ens)
        log(f"  predicted {min(c0 + cfg['predict_chunk'], len(windows))}/{len(windows)} windows")
    pred = pd.concat(out, ignore_index=True)
    return tidy_pred(pred, panel, meta)


def median_col(qcols):
    for c in qcols:
        if c.endswith("median") or c == "TiDE":
            return c
    raise KeyError(f"median column not found in {qcols}")


def tidy_pred(pred, panel, meta):
    """TiDE-median, TiDE-lo-95 ... (로그 공간) -> yhat, lo95, hi95 ... (명). 분위수는 단조 변환이라 그대로 되돌린다."""
    qcols = [c for c in pred.columns if c.startswith("TiDE")]
    pred["yhat"] = np.expm1(pred[median_col(qcols)])
    for c in qcols:
        if "-lo-" in c or "-hi-" in c:
            side, lv = c.split("-")[-2], c.split("-")[-1]
            pred[f"{side}{lv}"] = np.expm1(pred[c])
    # median_seed_sd는 로그 공간 표준편차 = 대략 seed 간 상대 변동
    return pred.drop(columns=qcols)


# 2025 test 결과 파일 이름 (train·2024 결과와 섞이지 않게 접미사를 붙인다)
TEST_SFX = "_test2025"
TEST_PLACEBO_ID_START = 1_000_000  # test placebo id가 train·2024 placebo id와 겹치지 않게


def prediction_windows(panel, cfg, meta, ev, test: bool, rng):
    """예측할 창 세 종류: 이벤트, 이벤트 직전, 정상일(placebo).
    test=False: train·2024 (주 분석 이벤트 + train·validation 정상일)
    test=True : 2025만 (test 이벤트 + 그 직전 창 + 2025 정상일)"""
    evw = ev[ev["include_test"] if test else ev["include_main"]].copy()
    evw["key"] = "E" + evw["event_id"].astype(str)
    pw = make_pre_windows(panel, cfg, meta, evw)
    pw["key"] = "B" + pw["event_id"].astype(str)
    pl = make_placebo(panel, cfg, meta, ev, rng,
                      splits=("test",) if test else ("validation", "train"),  # 순서가 바뀌면 표본이 달라짐 (이전 결과 재현)
                      id_start=TEST_PLACEBO_ID_START if test else 1)
    pl["key"] = "P" + pl["placebo_id"].astype(str)
    return evw, pw, pl


def stage_predict(cfg, P, use_test):
    """use_test=False: train·2024 창을 예측한다 (여러 번 돌려도 됨).
    use_test=True : 2025 창만 예측해 *_test2025 파일로 따로 저장한다 (train·2024 결과는 건드리지 않음).
                    한 번만: test2025_run_info.json이 있으면 막는다. 이 파일은 예측이 모두 저장된 뒤에 만든다
                    (중간에 에러가 나면 다시 돌릴 수 있음). evaluate·plot은 이 파일과 상관없이 다시 돌릴 수 있다."""
    from neuralforecast import NeuralForecast
    meta = json.loads((P["cache"] / "meta.json").read_text(encoding="utf-8"))
    panel = pd.read_parquet(P["cache"] / "panel.parquet")
    static_df = pd.read_parquet(P["cache"] / "static.parquet")
    ev = pd.read_csv(P["res"] / "event_list_used.csv")
    guard = P["res"] / "test2025_run_info.json"
    if use_test and guard.exists():
        # 07번 노트북과 같은 규칙: 2025 test는 한 번만
        raise SystemExit(f"2025 test 예측은 이미 실행됨 ({guard}). evaluate·plot은 그냥 다시 돌리면 된다. "
                         "예측을 다시 하려면 이 파일을 지우고 이유를 기록할 것.")
    nf_list = [NeuralForecast.load(path=str(P["model"] / f"seed{s}")) for s in cfg["seeds"]]
    # 정상일 표본: train·2024는 이전과 같은 seed, 2025는 별도 seed (train·2024 표본이 바뀌지 않게)
    rng = np.random.default_rng(2025 if use_test else 2024)
    sfx = TEST_SFX if use_test else ""
    evw, pw, pl = prediction_windows(panel, cfg, meta, ev, use_test, rng)

    log(f"predict events{sfx}: {len(evw)} windows")
    pe = predict_windows(nf_list, evw[["key", "station", "origin_ds"]], panel, static_df, cfg, meta)
    pe = attach_actuals(pe, evw.rename(columns={"event_id": "wid"}), panel, meta, "event")

    # 이벤트 직전 적합도: 이벤트 시작 pre_event_days일 전에서 예측
    log(f"predict pre-event{sfx}: {len(pw)} windows")
    pb = predict_windows(nf_list, pw[["key", "station", "origin_ds"]], panel, static_df, cfg, meta)
    pb = attach_actuals(pb, pw.rename(columns={"event_id": "wid"}), panel, meta, "pre_event")

    log(f"predict placebo{sfx}: {len(pl)} windows (월별: {pl.groupby('month').size().to_dict()})")
    pp = predict_windows(nf_list, pl[["key", "station", "origin_ds"]], panel, static_df, cfg, meta)
    pp = attach_actuals(pp, pl.rename(columns={"placebo_id": "wid"}), panel, meta, "placebo")

    # 저장은 예측이 모두 끝난 뒤에 한꺼번에
    pe.to_parquet(P["cache"] / f"pred_events{sfx}.parquet", index=False)
    pw.to_csv(P["res"] / f"pre_event_list{sfx}.csv", index=False, encoding="utf-8-sig")
    pb.to_parquet(P["cache"] / f"pred_pre{sfx}.parquet", index=False)
    pl.to_csv(P["res"] / f"placebo_list{sfx}.csv", index=False, encoding="utf-8-sig")
    pp.to_parquet(P["cache"] / f"pred_placebo{sfx}.parquet", index=False)
    # 팀 공통 형식 (SARIMAX·LightGBM과 같은 열)
    shared = pe[["station", "wid", "date", "time_bin", "step", "phase", "y", "yhat", "lo80", "hi80", "lo95", "hi95"]]
    shared = shared.rename(columns={"wid": "event_id"})
    shared.to_csv(P["res"] / f"tide_event_predictions{sfx}.csv.gz", index=False, encoding="utf-8-sig")
    if use_test:
        # 판정 기준을 함께 기록: 결과를 본 뒤에 기준을 바꾸지 않았음을 남긴다
        frozen = {k: cfg[k] for k in ["shock_consec_bins", "recovery_consec_bins", "main_recovery_days",
                                      "recovery_days", "max_event_days", "input_days", "levels",
                                      "placebo_per_station_month", "placebo_match_doy_days",
                                      "placebo_match_min_n", "pre_event_days", "seeds"]}
        guard.write_text(json.dumps(dict(run_at=time.strftime("%Y-%m-%d %H:%M:%S"), n_events=int(len(evw)),
                                         n_pre=int(len(pw)), n_placebo=int(len(pl)), frozen_settings=frozen),
                                    ensure_ascii=False, indent=2), encoding="utf-8")
        log(f"2025 test 예측 저장 완료, 실행 기록: {guard}")
    log("predict done")


def attach_actuals(pred, win, panel, meta, kind):
    T = meta["T"]
    sidx = {s: i for i, s in enumerate(meta["stations"])}
    win = win.set_index("key")
    pred["station"] = win.loc[pred["unique_id"], "station"].values
    pred["wid"] = win.loc[pred["unique_id"], "wid"].values
    pred["origin_ds"] = win.loc[pred["unique_id"], "origin_ds"].values
    pred["L"] = win.loc[pred["unique_id"], "event_steps_used"].values
    # 확인 구간 길이 (placebo만: 이 뒤로는 이벤트가 섞일 수 있어 평가에 쓰지 않음). 없으면 예측 길이 전체.
    pred["C"] = (win.loc[pred["unique_id"], "check_steps"].values if "check_steps" in win.columns
                 else 10 ** 9)
    pred["step"] = pred["ds"] - pred["origin_ds"]
    pred["phase"] = np.where(pred["step"] < pred["L"], "event", "recovery")
    idx = pred["station"].map(sidx).values * T + pred["ds"].values
    pred["y"] = panel["total"].values[idx].astype(float)
    pred["date"] = panel["date"].values[idx]
    pred["time_bin"] = panel["time_bin"].values[idx]
    pred["kind"] = kind
    return pred


# ============================================================== 4) evaluate
def max_run(b: np.ndarray) -> int:
    best = cur = 0
    for v in b:
        cur = cur + 1 if v else 0
        best = max(best, cur)
    return best


def window_metrics(g: pd.DataFrame, cfg, accuracy: bool = False) -> dict:
    g = g.sort_values("step")
    y, yh = g["y"].values, g["yhat"].values
    lo95, hi95, lo80, hi80 = g["lo95"].values, g["hi95"].values, g["lo80"].values, g["hi80"].values
    L = int(g["L"].iloc[0])
    ev = slice(0, L)
    gap = y - yh
    pct = y / np.maximum(yh, 1) - 1
    below, above = y < lo95, y > hi95
    d = dict(
        cum_gap=float(gap[ev].sum()),
        cum_pct=float(gap[ev].sum() / max(yh[ev].sum(), 1)),
        min_pct=float(pct[ev].min()), max_pct=float(pct[ev].max()),
        peak_step=int(np.argmin(pct[ev])),
        n_below95=int(below[ev].sum()), n_above95=int(above[ev].sum()),
        shock_detected=bool(max_run(below[ev]) >= cfg["shock_consec_bins"]),
        surge_detected=bool(max_run(above[ev]) >= cfg["shock_consec_bins"]),
        interval_width95=float(np.mean((hi95[ev] - lo95[ev]) / np.maximum(yh[ev], 1))),
        median_seed_sd=float(g["median_seed_sd"].values[ev].mean()) if "median_seed_sd" in g else np.nan,
        # 진단: 기준선이 실제 최대값의 5배를 넘는 시점이 있으면 불안정한 예측으로 표시
        pred_unstable=bool((yh > 5 * max(y.max(), 1)).any()),
    )
    # 하루 단위: 순손실(하루 합)과 시간대 이동(양의 차이/음의 차이)
    days = g["step"].values[ev] // NB
    dn, disp = [], []
    for k in np.unique(days):
        mk = days == k
        dn.append(gap[ev][mk].sum() / max(yh[ev][mk].sum(), 1))
        neg = -gap[ev][mk][gap[ev][mk] < 0].sum()
        disp.append(gap[ev][mk][gap[ev][mk] > 0].sum() / neg if neg > 0 else np.nan)
    d["daily_net_pct"] = float(np.mean(dn))
    d["shift_ratio"] = float(np.nanmean(disp)) if np.isfinite(disp).any() else np.nan
    # 회복: 이벤트 끝 이후, 95% 구간 안에 recovery_consec_bins 연속으로 들어온 첫 시점
    clock = ds_to_clock(g["ds"].values)
    end_clock = clock[L - 1]
    inside = ~(below | above)
    R = cfg["recovery_consec_bins"]
    for m in cfg["recovery_days"]:
        last = min(len(y), L + m * NB)
        r_found = None
        for r in range(L, last - R + 1):
            if inside[r: r + R].all():
                r_found = r
                break
        if r_found is None:
            d[f"rec_bins_m{m}"] = last - L
            d[f"rec_hours_m{m}"] = float((clock[last - 1] - end_clock) / pd.Timedelta(hours=1))
            d[f"rec_censored_m{m}"] = True
        else:
            d[f"rec_bins_m{m}"] = r_found - L
            d[f"rec_hours_m{m}"] = float((clock[r_found] - end_clock) / pd.Timedelta(hours=1)) if r_found > L - 1 else 0.0
            d[f"rec_censored_m{m}"] = False
        if r_found == L:
            d[f"rec_hours_m{m}"] = 0.0
    if not accuracy:
        return d
    # 정확도 (placebo·이벤트 직전 창 전용). 이벤트 창에서는 '실제-기준선' 차이가 곧 효과라서 모델 오차가 아니므로 내지 않는다.
    # placebo는 확인 구간(가짜 이벤트 + 회복 m일)까지만: 그 뒤는 이벤트가 섞일 수 있다.
    C = int(min(len(y), g["C"].iloc[0])) if "C" in g else len(y)
    yc, gc = y[:C], gap[:C]
    d["wape_day1"] = float(np.abs(gap[:NB]).sum() / max(y[:NB].sum(), 1))
    d["wape_all"] = float(np.abs(gc).sum() / max(yc.sum(), 1))
    d["mape_all"] = float(np.mean(np.abs(gc) / np.maximum(yc, 1)))
    d["bias_all"] = float(gc.sum() / max(yh[:C].sum(), 1))
    d["cover80"] = float(np.mean((yc >= lo80[:C]) & (yc <= hi80[:C])))
    d["cover95"] = float(np.mean((yc >= lo95[:C]) & (yc <= hi95[:C])))
    return d


def first_run_end(b: np.ndarray, k: int) -> int:
    """True가 k개 연속되는 첫 위치(그 연속의 마지막 인덱스). 없으면 큰 수."""
    cur = 0
    for i, v in enumerate(b):
        cur = cur + 1 if v else 0
        if cur >= k:
            return i
    return 10 ** 9


def match_events_to_placebo(em: pd.DataFrame, pm: pd.DataFrame, pp: pd.DataFrame, cfg,
                            splits=("train", "validation")) -> pd.DataFrame:
    """이벤트마다 비슷한 조건의 정상일(placebo)을 짝지어, '이 이벤트와 같은 상황에서 모델이 얼마나 틀리는가'를 붙인다.

    짝 조건: splits 기간의 placebo 중 연중 날짜가 ±placebo_match_doy_days일 안이고,
             확인 구간이 이벤트 길이 이상인 것 (그래서 placebo도 이벤트와 같은 길이로 잘라 잰다).
    같은 역 짝이 placebo_match_min_n개 이상이면 같은 역, 아니면 같은 역 유형(group)의 짝을 쓴다 (match_level).

    붙는 열 (모두 짝지은 정상일에서, 이벤트와 같은 길이 L로 잼)
      match_n             짝 수
      match_false_shock   정상일인데 '충격' 판정이 나온 비율 (이 이벤트의 shock_detected와 비교)
      match_wape          정상일 오차율 Σ|실제-기준선|/Σ실제 의 평균 (이 상황에서 모델의 보통 오차)
      match_cum_pct_sd    정상일 누적 차이(cum_pct)의 표준편차 (우연히 생기는 흔들림의 크기)
      match_p_low         정상일 cum_pct 중 이 이벤트 cum_pct 이하인 비율 ((개수+1)/(n+1)). 작을수록 정상일에서 보기 드문 감소
      match_p_high        같은 방식의 증가 쪽
    """
    k = cfg["shock_consec_bins"]
    pm = pm.reset_index(drop=True)
    pid = pm["placebo_id"].values
    Hmax = int(pp["step"].max()) + 1
    # placebo별 step 배열 (확인 구간 밖은 NaN)
    def piv(col):
        # copy=True: pandas 3(copy-on-write)에서는 .values가 읽기 전용이라 아래에서 NaN을 넣을 수 없다
        return pp.pivot(index="wid", columns="step", values=col).reindex(
            index=pid, columns=range(Hmax)).to_numpy(dtype=float, copy=True)
    Y, YH, LO = piv("y"), piv("yhat"), piv("lo95")
    C = pm["check_steps"].values
    out_of_check = np.arange(Hmax)[None, :] >= C[:, None]
    for A in (Y, YH, LO):
        A[out_of_check] = np.nan
    gap = Y - YH
    cumG, cumYH = np.cumsum(np.nan_to_num(gap), axis=1), np.cumsum(np.nan_to_num(YH), axis=1)
    cumA, cumY = np.cumsum(np.nan_to_num(np.abs(gap)), axis=1), np.cumsum(np.nan_to_num(Y), axis=1)
    below = np.nan_to_num(Y < LO).astype(bool) & ~out_of_check
    fs_end = np.array([first_run_end(b, k) for b in below])  # 이 step까지 보면 '충격' 판정

    ok_split = pm["split"].isin(list(splits)).values
    doy_p = pd.to_datetime(pm["origin_date"]).dt.day_of_year.values
    st_p, grp_p = pm["station"].values, pm["group"].values
    W, nmin = cfg["placebo_match_doy_days"], cfg["placebo_match_min_n"]

    rows = []
    for r in em.itertuples():
        L = int(r.event_steps_used)
        dd = np.abs(doy_p - pd.Timestamp(r.origin_date).day_of_year)
        base = ok_split & (np.minimum(dd, 365 - dd) <= W) & (C >= L)
        M = base & (st_p == r.station)
        level = "station"
        if M.sum() < nmin:
            M, level = base & (grp_p == r.group), "group"
        n = int(M.sum())
        if n == 0:
            rows.append(dict(event_id=r.event_id, match_level=level, match_n=0))
            continue
        cum = cumG[M, L - 1] / np.maximum(cumYH[M, L - 1], 1)
        rows.append(dict(
            event_id=r.event_id, match_level=level, match_n=n,
            match_false_shock=float((fs_end[M] <= L - 1).mean()),
            match_wape=float(np.mean(cumA[M, L - 1] / np.maximum(cumY[M, L - 1], 1))),
            match_cum_pct_sd=float(np.std(cum, ddof=1)) if n > 1 else np.nan,
            # 짝이 19개 미만이면 (개수+1)/(n+1)이 0.05 아래로 내려갈 수 없어 내지 않는다
            match_p_low=float((np.sum(cum <= r.cum_pct) + 1) / (n + 1)) if n >= 19 else np.nan,
            match_p_high=float((np.sum(cum >= r.cum_pct) + 1) / (n + 1)) if n >= 19 else np.nan))
    return em.merge(pd.DataFrame(rows), on="event_id", how="left")


def matched_summary(g: pd.DataFrame) -> dict:
    """유형별 요약에 붙일 '짝지은 정상일' 비교와 이벤트 직전 적합도."""
    m = g[g["match_n"].fillna(0) > 0] if "match_n" in g else g.iloc[0:0]
    d = dict(
        matched_events=len(m),
        match_station_share=(m["match_level"] == "station").mean() if len(m) else np.nan,
        match_n_median=m["match_n"].median() if len(m) else np.nan,
        # 이벤트별 짝의 위양성률 평균 = 이 유형의 이벤트와 같은 시기·역·길이에서 기대되는 '충격' 오판 비율
        match_false_shock_mean=m["match_false_shock"].mean() if len(m) else np.nan,
        shock_rate_matched=m["shock_detected"].mean() if len(m) else np.nan,
        match_wape_mean=m["match_wape"].mean() if len(m) else np.nan,
        match_cum_pct_sd_median=m["match_cum_pct_sd"].median() if len(m) else np.nan,
        # 짝지은 정상일 분포에서 하위 5% 밖(보기 드문 감소)인 이벤트 비율. 효과가 없으면 약 5%
        sig_decrease_rate=(m["match_p_low"].dropna() <= 0.05).mean() if m["match_p_low"].notna().any() else np.nan,
        sig_increase_rate=(m["match_p_high"].dropna() <= 0.05).mean() if m["match_p_high"].notna().any() else np.nan,
    )
    if "pre_wape" in g:
        b = g[g["pre_clean"].fillna(False).astype(bool)]
        d.update(pre_n=len(b), pre_wape_mean=b["pre_wape"].mean(), pre_bias_mean=b["pre_bias"].mean(),
                 pre_cover95_mean=b["pre_cover95"].mean(),
                 pre_shock_rate=b["pre_shock"].astype(float).mean(),
                 pre_has_event_rate=b["pre_has_event"].astype(float).mean())
    return d


def cluster_boot(df, col, cluster, n_iter, rng):
    """같은 날 시작한 이벤트(여러 역)를 한 묶음으로 리샘플링한 평균의 95% 구간."""
    v = df[[col, cluster]].dropna()
    if v.empty:
        return np.nan, np.nan
    groups = [g[col].values for _, g in v.groupby(cluster)]
    k = len(groups)
    stats = []
    for _ in range(n_iter):
        pick = rng.integers(0, k, k)
        stats.append(np.concatenate([groups[i] for i in pick]).mean())
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def summarize_by_type(main: pd.DataFrame, cfg, rng) -> pd.DataFrame:
    """유형별 충격·회복 요약 + 짝지은 정상일 비교 + 이벤트 직전 적합도."""
    mrec = cfg["main_recovery_days"]
    rows = []
    for lab, g in main.groupby("label"):
        lo, hi = cluster_boot(g, "cum_pct", "origin_date", cfg["bootstrap_iter"], rng)
        sh = g[g["shock_detected"]]
        rows.append(dict(label=lab, n_station_events=len(g), n_unique_origin_days=g["origin_date"].nunique(),
                         shock_rate=g["shock_detected"].mean(), surge_rate=g["surge_detected"].mean(),
                         cum_pct_mean=g["cum_pct"].mean(), cum_pct_ci_lo=lo, cum_pct_ci_hi=hi,
                         cum_pct_median=g["cum_pct"].median(), min_pct_median=g["min_pct"].median(),
                         daily_net_pct_mean=g["daily_net_pct"].mean(), shift_ratio_median=g["shift_ratio"].median(),
                         rec_hours_median=sh.loc[~sh[f"rec_censored_m{mrec}"].astype(bool), f"rec_hours_m{mrec}"].median()
                         if len(sh) else np.nan,
                         rec_censored_rate=sh[f"rec_censored_m{mrec}"].mean() if len(sh) else np.nan,
                         pred_unstable_rate=g["pred_unstable"].mean(),
                         interval_width95=g["interval_width95"].mean(),
                         flagged_prior_event=g["flag_prior_event_in_input"].mean(),
                         flagged_compound=g["flag_compound"].mean(),
                         seed_sd_pct=(g["median_seed_sd"]).mean(),
                         **matched_summary(g)))
    return pd.DataFrame(rows)


def event_and_pre_metrics(ev, pe, pb, pw, cfg) -> pd.DataFrame:
    """이벤트별 충격·회복 지표 + 이벤트 직전 적합도."""
    # 이벤트 창에는 정확도(wape·coverage)를 내지 않는다: 이벤트 구간의 '실제-기준선' 차이는 효과이지 모델 오차가 아님
    em = pd.DataFrame([dict(event_id=w, **window_metrics(g, cfg)) for w, g in pe.groupby("wid")])
    em = ev.merge(em, on="event_id", how="inner")
    if pb is not None:
        bm = pd.DataFrame([dict(event_id=w, **window_metrics(g, cfg, accuracy=True)) for w, g in pb.groupby("wid")])
        bm = bm[["event_id", "wape_all", "bias_all", "cover95", "shock_detected", "surge_detected"]].rename(columns={
            "wape_all": "pre_wape", "bias_all": "pre_bias", "cover95": "pre_cover95",
            "shock_detected": "pre_shock", "surge_detected": "pre_surge"})
        bm = pw[["event_id", "pre_clean", "pre_has_event"]].merge(bm, on="event_id", how="inner")
        em = em.merge(bm, on="event_id", how="left")
    return em


def placebo_metrics(pp, pl, ev, cfg) -> pd.DataFrame:
    pm = pd.DataFrame([dict(placebo_id=w, **window_metrics(g, cfg, accuracy=True)) for w, g in pp.groupby("wid")])
    pm = pl.merge(pm, on="placebo_id", how="inner")
    pm = pm.merge(ev.drop_duplicates("station")[["station", "group"]], on="station", how="left")
    pm["length_days"] = np.ceil(pm["event_steps_used"] / NB).astype(int)
    return pm


PLACEBO_AGG = dict(n=("placebo_id", "size"), wape_day1=("wape_day1", "mean"),
                   wape_all=("wape_all", "mean"), mape_all=("mape_all", "mean"), bias_all=("bias_all", "mean"),
                   cover80=("cover80", "mean"), cover95=("cover95", "mean"),
                   false_shock_rate=("shock_detected", "mean"), false_surge_rate=("surge_detected", "mean"),
                   interval_width95=("interval_width95", "mean"))


def stage_evaluate(cfg, P):
    rng = np.random.default_rng(7)
    ev = pd.read_csv(P["res"] / "event_list_used.csv")
    pe = pd.read_parquet(P["cache"] / "pred_events.parquet")
    pp = pd.read_parquet(P["cache"] / "pred_placebo.parquet")
    pl = pd.read_csv(P["res"] / "placebo_list.csv")
    mrec = cfg["main_recovery_days"]

    log("event metrics")
    pre_f = P["cache"] / "pred_pre.parquet"
    pb = pd.read_parquet(pre_f) if pre_f.exists() else None
    pw = pd.read_csv(P["res"] / "pre_event_list.csv") if pre_f.exists() else None
    em = event_and_pre_metrics(ev, pe, pb, pw, cfg)

    log("placebo metrics")
    pm = placebo_metrics(pp, pl, ev, cfg)
    pm.to_csv(P["res"] / "placebo_metrics.csv", index=False, encoding="utf-8-sig")

    # 이벤트마다 짝지은 정상일과 비교 (같은 역 또는 같은 역 유형, 연중 ±N일, 같은 길이)
    log("match events to placebo")
    em = match_events_to_placebo(em, pm, pp, cfg)
    em.to_csv(P["res"] / "event_metrics.csv", index=False, encoding="utf-8-sig")

    # placebo 요약: 정확도, coverage, 위양성률
    agg = PLACEBO_AGG
    acc = pm.groupby("split").agg(**agg).reset_index()
    acc.to_csv(P["res"] / "placebo_accuracy.csv", index=False, encoding="utf-8-sig")
    accg = pm.groupby(["split", "group"]).agg(n=("placebo_id", "size"), wape_day1=("wape_day1", "mean"),
                                              cover95=("cover95", "mean"),
                                              false_shock_rate=("shock_detected", "mean")).reset_index()
    accg.to_csv(P["res"] / "placebo_accuracy_by_group.csv", index=False, encoding="utf-8-sig")
    # 월별 (계절마다 기준선 품질이 다르다: 여름 이벤트는 여름 정상일과 비교해야 함)
    accm = pm.groupby(["split", "month"]).agg(**agg).reset_index()
    accm.to_csv(P["res"] / "placebo_accuracy_by_month.csv", index=False, encoding="utf-8-sig")
    # 길이별 위양성률 (가짜 이벤트가 길수록 '충격' 판정 기회가 많다)
    accl = pm.groupby(["split", "length_days"]).agg(n=("placebo_id", "size"),
                                                    false_shock_rate=("shock_detected", "mean"),
                                                    false_surge_rate=("surge_detected", "mean")).reset_index()
    accl.to_csv(P["res"] / "placebo_false_shock_by_length.csv", index=False, encoding="utf-8-sig")

    # 이벤트 요약 (유형별) — 주 분석 = include_main
    main = em[em["include_main"]]
    by_type = summarize_by_type(main, cfg, rng)
    fp = acc.set_index("split")["false_shock_rate"].to_dict()
    by_type["placebo_false_shock_rate_train"] = fp.get("train", np.nan)
    by_type["placebo_false_shock_rate_valid"] = fp.get("validation", np.nan)
    by_type.to_csv(P["res"] / "event_summary_by_type.csv", index=False, encoding="utf-8-sig")

    # 역 유형별
    rows = []
    for (lab, grp), g in main.groupby(["label", "group"]):
        lo, hi = cluster_boot(g, "cum_pct", "origin_date", cfg["bootstrap_iter"], rng)
        rows.append(dict(label=lab, group=grp, n=len(g), n_days=g["origin_date"].nunique(),
                         cum_pct_mean=g["cum_pct"].mean(), ci_lo=lo, ci_hi=hi,
                         shock_rate=g["shock_detected"].mean(),
                         rec_hours_median=g.loc[g["shock_detected"] & ~g[f"rec_censored_m{mrec}"].astype(bool),
                                                f"rec_hours_m{mrec}"].median()))
    pd.DataFrame(rows).to_csv(P["res"] / "event_summary_by_group.csv", index=False, encoding="utf-8-sig")

    # 코로나 전/후
    rows = []
    for (lab, per), g in main.groupby(["label", "period"]):
        lo, hi = cluster_boot(g, "cum_pct", "origin_date", cfg["bootstrap_iter"], rng)
        rows.append(dict(label=lab, period=per, n=len(g), n_days=g["origin_date"].nunique(),
                         cum_pct_mean=g["cum_pct"].mean(), ci_lo=lo, ci_hi=hi,
                         shock_rate=g["shock_detected"].mean()))
    pd.DataFrame(rows).to_csv(P["res"] / "event_summary_by_period.csv", index=False, encoding="utf-8-sig")

    # 회복 m 민감도
    rows = []
    for lab, g in main.groupby("label"):
        sh = g[g["shock_detected"]]
        for m in cfg["recovery_days"]:
            rc = sh[~sh[f"rec_censored_m{m}"].astype(bool)]  # 회복한 이벤트만
            rows.append(dict(label=lab, m_days=m, n_shocked=len(sh),
                             rec_hours_median=rc[f"rec_hours_m{m}"].median() if len(rc) else np.nan,
                             rec_hours_mean=rc[f"rec_hours_m{m}"].mean() if len(rc) else np.nan,
                             censored_rate=sh[f"rec_censored_m{m}"].mean() if len(sh) else np.nan))
    pd.DataFrame(rows).to_csv(P["res"] / "recovery_sensitivity.csv", index=False, encoding="utf-8-sig")

    # 시간대 프로파일 (이벤트 구간, 유형 x 시간대 평균 % 차이)
    pe = pe.merge(em[["event_id", "label", "include_main"]], left_on="wid", right_on="event_id")
    pe = pe[pe["include_main"]]
    # 평균은 '합계의 비율' Σ(실제-기준선)/Σ기준선 로 낸다. 비율의 평균은 기준선이 작은 시점에서 폭발한다.
    pe["gap"] = pe["y"] - pe["yhat"]
    ev_ph = pe[pe["phase"] == "event"].groupby(["label", "time_bin"])[["gap", "yhat"]].sum()
    prof = (ev_ph["gap"] / ev_ph["yhat"]).unstack().reindex(columns=BINS)
    prof.to_csv(P["res"] / "timebin_profile.csv", encoding="utf-8-sig")
    # 이벤트 시간 경로 (step별 평균 % 차이)
    traj = pe.groupby(["label", "step"]).agg(gap=("gap", "sum"), yhat=("yhat", "sum"),
                                             count=("gap", "size")).reset_index()
    traj["mean"] = traj["gap"] / traj["yhat"]
    traj.to_csv(P["res"] / "event_trajectory.csv", index=False, encoding="utf-8-sig")
    pp_raw = pp  # 2025 test 이벤트를 train·2024 정상일과도 짝짓기 위해 남겨 둔다
    pp = pp.merge(pl[["placebo_id", "split"]], left_on="wid", right_on="placebo_id", how="left")
    pp = pp[pp["step"] < pp["C"]]  # placebo 확인 구간 밖은 이벤트가 섞일 수 있어 뺀다
    pp["pct"] = (pp["y"] / np.maximum(pp["yhat"], 1) - 1).clip(-1, 3)
    ptraj = pp.groupby(["split", "step"])["pct"].quantile([0.05, 0.5, 0.95]).unstack().reset_index()
    ptraj.columns = ["split", "step", "p05", "p50", "p95"]
    ptraj.to_csv(P["res"] / "placebo_trajectory.csv", index=False, encoding="utf-8-sig")

    # 유형별 placebo 띠: 정상일 창을 그 유형의 이벤트 수 n개만큼 뽑아 합계 비율을 내는 것을 반복(부트스트랩)
    # -> "정상일 n개의 평균이 우연히 이 정도까지는 흔들린다"는 기준. 이벤트 평균 경로와 같은 척도.
    pp["gap"] = pp["y"] - pp["yhat"]
    Gdf = pp.pivot(index="wid", columns="step", values="gap")
    steps = Gdf.columns.values
    G = Gdf.values
    Y = pp.pivot(index="wid", columns="step", values="yhat").reindex(index=Gdf.index, columns=steps).values
    W = G.shape[0]
    rows = []
    for lab, n in main.groupby("label").size().items():
        sims = np.empty((cfg["bootstrap_iter"], G.shape[1]))
        for b in range(cfg["bootstrap_iter"]):
            k = rng.integers(0, W, n)
            with np.errstate(invalid="ignore", divide="ignore"):
                sims[b] = np.nansum(G[k], axis=0) / np.where(np.isnan(Y[k]).all(axis=0), np.nan,
                                                             np.nansum(Y[k], axis=0))
        with np.errstate(invalid="ignore"):
            lo, hi = np.nanpercentile(sims, [2.5, 97.5], axis=0)
        rows.append(pd.DataFrame({"label": lab, "step": steps, "lo": lo, "hi": hi, "n": n}))
    pd.concat(rows).to_csv(P["res"] / "placebo_band_by_label.csv", index=False, encoding="utf-8-sig")

    write_summary(cfg, P, acc, by_type, em)
    if (P["cache"] / f"pred_events{TEST_SFX}.parquet").exists():
        evaluate_test(cfg, P, ev, pm, pp_raw, acc)
    log("evaluate done")


def evaluate_test(cfg, P, ev, pm_tv, pp_tv, acc_tv):
    """2025 test 평가. train·2024와 같은 표를 *_test2025 파일로 따로 낸다.
    이벤트의 주 비교 기준은 2025 정상일(둘 다 모델이 처음 보는 해). train·2024 정상일과 짝지은 결과는 tv_ 열로 참고."""
    log("evaluate 2025 test")
    rng = np.random.default_rng(2025)
    R, Cc, S = P["res"], P["cache"], TEST_SFX
    pe = pd.read_parquet(Cc / f"pred_events{S}.parquet")
    pb = pd.read_parquet(Cc / f"pred_pre{S}.parquet")
    pw = pd.read_csv(R / f"pre_event_list{S}.csv")
    pp = pd.read_parquet(Cc / f"pred_placebo{S}.parquet")
    pl = pd.read_csv(R / f"placebo_list{S}.csv")

    pm = placebo_metrics(pp, pl, ev, cfg)
    pm.to_csv(R / f"placebo_metrics{S}.csv", index=False, encoding="utf-8-sig")
    em = event_and_pre_metrics(ev, pe, pb, pw, cfg)
    em = match_events_to_placebo(em, pm, pp, cfg, splits=("test",))
    # 참고: train·2024 정상일과 짝지은 결과 (모델이 본 해의 정상일이라 오차를 작게 잡을 수 있음)
    tv = match_events_to_placebo(em[["event_id", "station", "group", "origin_date", "event_steps_used", "cum_pct"]],
                                 pm_tv, pp_tv, cfg)
    tv = tv.drop(columns=["station", "group", "origin_date", "event_steps_used", "cum_pct"]).add_prefix("tv_")
    em = em.merge(tv.rename(columns={"tv_event_id": "event_id"}), on="event_id", how="left")
    em.to_csv(R / f"event_metrics{S}.csv", index=False, encoding="utf-8-sig")

    # 정상일 성능: train·2024·2025를 한 표로
    acc_t = pm.groupby("split").agg(**PLACEBO_AGG).reset_index()
    acc_all = pd.concat([acc_tv, acc_t], ignore_index=True)
    acc_all.to_csv(R / f"placebo_accuracy{S}.csv", index=False, encoding="utf-8-sig")
    pm.groupby("month").agg(**PLACEBO_AGG).reset_index().to_csv(
        R / f"placebo_accuracy_by_month{S}.csv", index=False, encoding="utf-8-sig")
    pm.groupby("length_days").agg(n=("placebo_id", "size"), false_shock_rate=("shock_detected", "mean"),
                                  false_surge_rate=("surge_detected", "mean")).reset_index().to_csv(
        R / f"placebo_false_shock_by_length{S}.csv", index=False, encoding="utf-8-sig")

    by_type = summarize_by_type(em, cfg, rng)
    tvs = []
    for lab, g in em.groupby("label"):
        m = g[g["tv_match_n"].fillna(0) > 0]
        tvs.append(dict(label=lab, tv_match_false_shock_mean=m["tv_match_false_shock"].mean(),
                        tv_match_wape_mean=m["tv_match_wape"].mean(),
                        tv_sig_decrease_rate=(m["tv_match_p_low"].dropna() <= 0.05).mean()
                        if m["tv_match_p_low"].notna().any() else np.nan))
    by_type = by_type.merge(pd.DataFrame(tvs), on="label", how="left")
    by_type["placebo_false_shock_rate_test"] = float(pm["shock_detected"].mean()) if len(pm) else np.nan
    by_type.to_csv(R / f"event_summary{S}.csv", index=False, encoding="utf-8-sig")
    write_test_summary(cfg, P, acc_all, by_type, pm)


def write_test_summary(cfg, P, acc_all, by_type, pm):
    """summary.txt 끝에 '4. 2025 test' 섹션을 붙인다 (evaluate를 다시 돌리면 summary.txt가 새로 쓰이므로 중복되지 않음)."""
    L = ["", "=" * 100, "4. 2025 test (모델이 처음 보는 해. 판정 기준은 test 실행 전에 고정, test2025_run_info.json 참고)", ""]
    L.append("4a. 정상일(placebo) 성능: train / 2024 / 2025")
    L.append(acc_all.round(4).to_string(index=False))
    L.append("")
    L.append("4b. 2025 월별 정상일")
    L.append(pm.groupby("month").agg(n=("placebo_id", "size"), wape_day1=("wape_day1", "mean"),
                                     cover95=("cover95", "mean"),
                                     false_shock_rate=("shock_detected", "mean")).round(3).reset_index()
             .to_string(index=False))
    L.append("")
    L.append("4c. 2025 이벤트 유형별 충격 (짝 = 2025 정상일, tv_ = train·2024 정상일과 짝지은 참고값)")
    cols = [c for c in ["label", "n_station_events", "n_unique_origin_days", "shock_rate", "match_false_shock_mean",
                        "tv_match_false_shock_mean", "cum_pct_mean", "cum_pct_ci_lo", "cum_pct_ci_hi",
                        "match_wape_mean", "sig_decrease_rate", "tv_sig_decrease_rate", "match_n_median",
                        "rec_hours_median", "rec_censored_rate"] if c in by_type]
    L.append(by_type[cols].round(3).to_string(index=False))
    if "pre_wape_mean" in by_type:
        L.append("")
        L.append(f"4d. 2025 이벤트 직전 {cfg['pre_event_days']}일 적합도")
        cols = ["label", "pre_n", "pre_wape_mean", "pre_bias_mean", "pre_cover95_mean", "pre_shock_rate",
                "pre_has_event_rate"]
        L.append(by_type[cols].round(3).to_string(index=False))
    L.append("")
    L.append("읽는 법: 4a에서 2025 정상일 성능이 train·2024와 비슷하면 모델이 새 해에도 통한다는 뜻.")
    L.append("  2025 정상일은 역 x 월 3개라 같은 역 짝이 부족해 대부분 같은 역 유형(group) 단위로 짝지어진다.")
    L.append("  2025 이벤트는 수가 적어(유형별 표 3. 제외·표시 현황의 test 열) 유형별 결과는 참고용으로 읽는다.")
    f = P["res"] / "summary.txt"
    f.write_text(f.read_text(encoding="utf-8") + "\n".join(L), encoding="utf-8")
    print("\n".join(L))


def write_summary(cfg, P, acc, by_type, em):
    pd.set_option("display.width", 200)
    L = ["TiDE 반사실 기준선: 극한기후 충격·회복 요약", ""]
    L.append(f"설정: 입력 {cfg['input_days']}일, 이벤트 상한 {cfg['max_event_days']}일, 회복 관찰 m={cfg['main_recovery_days']}일"
             f"(민감도 {cfg['recovery_days']}), seed {cfg['seeds']}")
    L.append(f"충격 판정: 95% 구간 아래 {cfg['shock_consec_bins']}시간대 연속 / 회복: 95% 구간 안 {cfg['recovery_consec_bins']}시간대 연속")
    L.append("")
    L.append("1. placebo(정상일) 정확도와 예측구간 (기준선 품질, 위양성률)")
    L.append(acc.round(4).to_string(index=False))
    L.append("  (placebo 길이는 이벤트 길이 분포에서 뽑음. 정확도는 확인 구간 = 가짜 이벤트 + 회복 m일 기준)")
    mf = P["res"] / "placebo_accuracy_by_month.csv"
    if mf.exists():
        accm = pd.read_csv(mf)
        L.append("")
        L.append("1b. 월별 placebo (train+validation 합침): 계절마다 기준선 품질이 다르다")
        wc = ["wape_day1", "cover95", "false_shock_rate"]
        t = accm[["month", "n"]].copy()
        for c in wc:
            t[c] = accm[c] * accm["n"]
        t = t.groupby("month").sum()
        t[wc] = t[wc].div(t["n"], axis=0)
        t = t.reset_index()
        L.append(t.round(3).to_string(index=False))
    L.append("")
    L.append("2. 이벤트 유형별 충격·회복 (주 분석: 코로나 등 가리기 기간이 입력·예측에 걸린 이벤트 제외)")
    cols = ["label", "n_station_events", "n_unique_origin_days", "shock_rate", "cum_pct_mean", "cum_pct_ci_lo",
            "cum_pct_ci_hi", "daily_net_pct_mean", "shift_ratio_median", "rec_hours_median", "rec_censored_rate", "pred_unstable_rate",
            "placebo_false_shock_rate_valid"]
    L.append(by_type[cols].round(3).to_string(index=False))
    L.append("")
    L.append("2b. 이벤트마다 짝지은 정상일과 비교 (같은 역 또는 같은 역 유형, 연중 ±"
             f"{cfg['placebo_match_doy_days']}일, 이벤트와 같은 길이)")
    cols = [c for c in ["label", "matched_events", "match_station_share", "match_n_median", "shock_rate_matched",
                        "match_false_shock_mean", "match_wape_mean", "match_cum_pct_sd_median", "cum_pct_mean",
                        "sig_decrease_rate", "sig_increase_rate"] if c in by_type]
    L.append(by_type[cols].round(3).to_string(index=False))
    if "pre_wape_mean" in by_type:
        L.append("")
        L.append(f"2c. 이벤트 직전 {cfg['pre_event_days']}일 적합도 (이벤트 시작 {cfg['pre_event_days']}일 전에서 예측, 가리기 없는 창만)")
        cols = ["label", "pre_n", "pre_wape_mean", "pre_bias_mean", "pre_cover95_mean", "pre_shock_rate", "pre_has_event_rate"]
        L.append(by_type[cols].round(3).to_string(index=False))
    L.append("")
    L.append("읽는 법")
    L.append("- cum_pct: 이벤트 구간 (실제-기준선)/기준선 합. 음수 = 이용객 감소. CI는 같은 날 시작한 이벤트를 묶은 cluster bootstrap 95%.")
    L.append("- shock_rate는 placebo 위양성률보다 뚜렷이 높아야 '충격이 있다'고 말할 수 있다. 비교 기준은 전체 위양성률보다")
    L.append("  2b의 match_false_shock_mean(같은 시기·역·길이의 정상일 위양성률)이 더 공정하다 (shock_rate_matched와 비교).")
    L.append("- match_wape_mean: 이 유형의 이벤트와 같은 상황의 정상일에서 모델의 보통 오차(이벤트 하나의 시간대별 절대 오차).")
    L.append("  이벤트 하나의 cum_pct가 이보다 작으면 그 이벤트만으로는 판단하기 어렵다. 평균 효과가 있는지는 cum_pct_mean의 CI로 판단한다.")
    L.append("- sig_decrease_rate: 이벤트 cum_pct가 짝지은 정상일 분포의 하위 5%보다 낮은 비율. 효과가 없으면 약 5%.")
    L.append("- 2c: 이벤트 직전에도 기준선이 크게 어긋나면(pre_shock, 큰 pre_bias) 그 이벤트의 충격 추정도 믿기 어렵다.")
    L.append("  pre_has_event_rate = 직전 기간에 다른 이벤트(또는 그 회복 구간)가 있던 비율 (폭염 연속 등).")
    L.append("- daily_net_pct: 하루 합 기준 순감소. shift_ratio: 늘어난 시간대 합 / 줄어든 시간대 합 (1에 가까우면 감소가 아니라 이동).")
    L.append("- rec_hours_median: 이벤트가 끝난 시각부터 회복까지 시간의 중앙값(충격이 감지되고 관찰 기간 안에 회복한 이벤트만).")
    L.append("  rec_censored_rate = 충격이 감지된 이벤트 중 관찰 기간 m 안에 회복하지 못한 비율. 둘을 같이 읽어야 한다.")
    L.append("- 7~8월은 폭염 구간과 회복 구간을 가려서 학습 데이터의 약 절반만 남는다. 여름 기준선의 불확실성이 다른 계절보다 크다.")
    L.append("- 회복 시간은 예측구간 폭에 영향을 받는다(구간이 넓을수록 빨리 회복한 것처럼 보임). 모델 비교 때 interval_width95를 같이 볼 것.")
    L.append("- train 기간 이벤트의 기준선은 같은 기간 정상 구간으로 학습한 모델이 그린 것이다(이벤트 구간은 학습에서 가림).")
    L.append("")
    L.append("3. 제외·표시 현황 (분석 대상 이벤트)")
    ev = pd.read_csv(P["res"] / "event_list_used.csv")
    ev = ev[ev["analysis"]]
    ex = ev.groupby("label").agg(
        total=("event_id", "size"), included=("include_main", "sum"),
        excl_masked_input=("excl_masked_input", "sum"), excl_masked_horizon=("excl_masked_horizon", "sum"),
        excl_no_history=("excl_no_history", "sum"), excl_myeongjeol=("excl_myeongjeol", "sum"),
        test=("split", lambda s: (s == "test").sum()), holiday=("flag_holiday", "sum"),
        long_event=("long_event", "sum"), prior_event_in_input=("flag_prior_event_in_input", "sum"),
        compound=("flag_compound", "sum")).reset_index()
    L.append(ex.to_string(index=False))
    (P["res"] / "summary.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


# ============================================================== 5) plot
PAL = dict(blue="#257de0", orange="#f47230", aqua="#00b894", yellow="#f2a600", magenta="#ee7fac",
           green="#008a17", violet="#6a4ce2", red="#ec4647", gray="#efefef",
           text="#191919", text2="#666666", grid="#e6e6e6")
LABEL_COLOR = {"폭염 주의보급": PAL["orange"], "폭염 경보급": PAL["red"], "한파 주의보급": PAL["blue"],
               "호우 주의보급": PAL["aqua"], "호우 경보급": PAL["violet"]}
GROUP_ORDER = ["Employment", "Commercial & Leisure", "Mixed", "Residential"]


def setup_mpl():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    nanum = Path("/usr/share/fonts/truetype/nanum/NanumGothic.ttf")  # Colab: apt-get install fonts-nanum
    if nanum.exists():
        font_manager.fontManager.addfont(str(nanum))
    names = {f.name for f in font_manager.fontManager.ttflist}
    for f in ["Malgun Gothic", "NanumGothic", "AppleGothic", "Noto Sans CJK KR", "Noto Sans KR"]:
        if f in names:
            plt.rcParams["font.family"] = f
            break
    else:
        log("한글 폰트를 찾지 못함 (Colab: !apt-get -qq install fonts-nanum 후 런타임 재시작)")
    plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": PAL["text2"], "axes.labelcolor": PAL["text"],
                         "xtick.color": PAL["text2"], "ytick.color": PAL["text2"], "axes.grid": True,
                         "grid.color": PAL["grid"], "grid.linewidth": 0.8, "lines.linewidth": 2,
                         "figure.dpi": 110, "savefig.dpi": 150, "savefig.bbox": "tight",
                         "legend.frameon": False})
    return plt


FIG09_TEXT = {
    "ko": dict(
        names={"폭염 주의보급": "폭염 주의보급", "폭염 경보급": "폭염 경보급", "한파 주의보급": "한파 주의보급",
               "호우 주의보급": "호우 주의보급", "호우 경보급": "호우 경보급"},
        n_fmt="n={n}\n({d}일)",
        suptitle="이벤트 vs 짝지은 정상일 (같은 역 또는 같은 역 유형, 연중 ±30일, 같은 길이)",
        a_title="A. '충격'으로 판정된 이벤트 비율", a_ylab="'충격'으로 판정된 비율 (%)",
        a_event="실제 이벤트", a_normal="짝지은 정상일 (효과 0일 때의 오판)", a_ratio="×{r:.1f}",
        b_title="B. 이벤트 기간 이용객 변화 평균", b_ylab="(실제 - 기준선) / 기준선 (%)",
        b_sig="95% CI가 0을 포함하지 않음", b_ns="95% CI가 0을 포함",
        c_title="C. 정상일 분포 하위 5%보다 더 줄어든 이벤트", c_ylab="이벤트 비율 (%)",
        c_ref="효과가 없을 때 기대값 (5%)",
        note="A: 실제가 95% 예측구간 아래로 2시간대 연속이면 '충격'. 정상일 막대는 같은 판정을 평범한 날에 적용한 값(위양성). "
             "×는 이벤트/정상일 배수.\nB: 같은 날 시작한 이벤트를 묶은 cluster bootstrap 95% CI. "
             "C: 이벤트마다 자기 짝 정상일들의 변화율 분포와 비교 (단측 p ≤ 0.05).",
        font=None, out="fig09_matched_placebo.png"),
    "en": dict(
        names={"폭염 주의보급": "Heatwave\nadvisory", "폭염 경보급": "Heatwave\nwarning",
               "한파 주의보급": "Cold wave\nadvisory", "호우 주의보급": "Heavy rain\nadvisory",
               "호우 경보급": "Heavy rain\nwarning"},
        n_fmt="n={n}\n({d} days)",
        suptitle="Extreme-weather events vs matched normal days (same station or station type, ±30 days of year, same length)",
        a_title="A. Share of events flagged as a 'shock'", a_ylab="Flagged as a 'shock' (%)",
        a_event="Weather events", a_normal="Matched normal days (false alarms)", a_ratio="×{r:.1f}",
        b_title="B. Average ridership change during the event", b_ylab="(Actual − baseline) / baseline (%)",
        b_sig="95% CI excludes 0", b_ns="95% CI includes 0",
        c_title="C. Events with a drop beyond normal-day noise", c_ylab="Share of events (%)",
        c_ref="Expected with no effect (5%)",
        note="A: 'shock' = actual below the 95% prediction interval for 2 consecutive time bins; the grey bar applies "
             "the same rule to normal days. × = event / normal-day ratio.\nB: cluster bootstrap 95% CI "
             "(events starting on the same day resampled together). C: each event's change compared with "
             "its own matched normal days (one-sided p ≤ 0.05).",
        font=["Arial", "DejaVu Sans"], out="fig09_matched_placebo_en.png"),
}


def plot_fig09(plt, R, Fd, labels):
    """fig09: 이벤트 vs 짝지은 정상일.
    A 충격 판정 비율(이벤트 vs 정상일 위양성), B 평균 변화와 95% CI, C 정상일 분포보다 확실히 줄어든 비율.
    이전 판의 '|평균 변화| vs 정상일 WAPE' 비교는 쓰지 않는다: 수백 개 이벤트의 평균을 이벤트 하나의
    시간대별 절대 오차와 비교한 것이라, 평균 효과가 있는지(B의 CI)와 다른 질문에 답한다."""
    bt = pd.read_csv(R / "event_summary_by_type.csv").set_index("label").reindex(labels)
    if "match_false_shock_mean" not in bt:
        return
    ev_col, nm_col = PAL["blue"], "#b3b3b3"
    x = np.arange(len(labels))
    for lang, T in FIG09_TEXT.items():
        rc = {"font.family": T["font"]} if T["font"] else {}
        with plt.rc_context(rc):
            fig, axes = plt.subplots(1, 3, figsize=(16, 5.2))
            ticks = [f"{T['names'][l]}\n" + T["n_fmt"].format(n=int(bt.loc[l, "n_station_events"]),
                                                                d=int(bt.loc[l, "n_unique_origin_days"]))
                     for l in labels]

            # A. 충격 판정 비율
            ax = axes[0]
            ev, nm = bt["shock_rate_matched"] * 100, bt["match_false_shock_mean"] * 100
            ax.bar(x - 0.19, ev, 0.36, color=ev_col, label=T["a_event"])
            ax.bar(x + 0.19, nm, 0.36, color=nm_col, label=T["a_normal"])
            for xi, (a, b) in enumerate(zip(ev, nm)):
                ax.text(xi - 0.19, a + 0.4, f"{a:.0f}%", ha="center", va="bottom", fontsize=8.5, color=PAL["text"])
                ax.text(xi + 0.19, b + 0.4, f"{b:.0f}%", ha="center", va="bottom", fontsize=8.5, color=PAL["text2"])
                ax.text(xi, max(a, b) + 3.2, T["a_ratio"].format(r=a / b), ha="center", va="bottom",
                        fontsize=10, fontweight="bold", color=PAL["text"])
            ax.set_ylim(0, max(ev.max(), nm.max()) * 1.32)
            ax.set_ylabel(T["a_ylab"])
            ax.legend(fontsize=8.5, loc="upper right")

            # B. 평균 변화 + 95% CI
            ax = axes[1]
            m, lo, hi = bt["cum_pct_mean"] * 100, bt["cum_pct_ci_lo"] * 100, bt["cum_pct_ci_hi"] * 100
            ax.axhline(0, color=PAL["text2"], lw=1)
            sig = (hi < 0) | (lo > 0)
            for xi in x:
                s = bool(sig.iloc[xi])
                ax.errorbar(xi, m.iloc[xi], yerr=[[m.iloc[xi] - lo.iloc[xi]], [hi.iloc[xi] - m.iloc[xi]]],
                            fmt="o", ms=9, color=ev_col, mfc=ev_col if s else "white", mew=2, capsize=5, lw=2,
                            label=(T["b_sig"] if s else T["b_ns"]))
                ax.text(xi + 0.12, m.iloc[xi], f"{m.iloc[xi]:+.1f}%", ha="left", va="center", fontsize=9,
                        color=PAL["text"])
            h, lb = ax.get_legend_handles_labels()
            uniq = dict(zip(lb, h))
            ax.legend([uniq[k] for k in (T["b_sig"], T["b_ns"]) if k in uniq],
                      [k for k in (T["b_sig"], T["b_ns"]) if k in uniq], fontsize=8.5, loc="lower right")
            ax.set_xlim(-0.5, len(labels) - 0.5)
            ax.set_ylim(min(lo.min() * 1.25, -1), max(hi.max(), 0) + 2)
            ax.set_ylabel(T["b_ylab"])

            # C. 정상일 분포보다 확실히 줄어든 이벤트 비율
            ax = axes[2]
            sd = bt["sig_decrease_rate"] * 100
            ax.bar(x, sd, 0.5, color=ev_col)
            ax.axhline(5, color=PAL["text"], lw=1.2, ls="--", label=T["c_ref"])
            ax.legend(fontsize=8.5, loc="upper right")
            for xi, v in enumerate(sd):
                ax.text(xi, v + 0.6, f"{v:.0f}%", ha="center", va="bottom", fontsize=8.5, color=PAL["text"])
            ax.set_ylim(0, sd.max() * 1.2)
            ax.set_ylabel(T["c_ylab"])

            for ax, key in zip(axes, ["a_title", "b_title", "c_title"]):
                ax.set_xticks(x, ticks, fontsize=8.5)
                ax.set_title(T[key], fontsize=11, loc="left", color=PAL["text"])
                ax.grid(axis="x", visible=False)
                ax.set_axisbelow(True)
            fig.suptitle(T["suptitle"], fontsize=12.5, x=0.01, ha="left", color=PAL["text"])
            fig.text(0.01, -0.06, T["note"], fontsize=8, color=PAL["text2"], ha="left", va="top")
            fig.tight_layout()
            fig.savefig(Fd / T["out"]); plt.close(fig)


def stage_plot(cfg, P):
    plt = setup_mpl()
    import matplotlib.colors as mcolors
    R, Fd = P["res"], P["fig"]
    mrec = cfg["main_recovery_days"]
    em = pd.read_csv(R / "event_metrics.csv")
    main = em[em["include_main"]]
    labels = [l for l in LABEL_COLOR if l in set(main["label"])]

    # fig01 학습 곡선
    # 학습 곡선은 train 단계에서만 생긴다. 저장된 모델로 predict부터 다시 돌린 경우엔 없을 수 있다.
    cur_f = R / "training_curves.csv"
    cur = pd.read_csv(cur_f) if cur_f.exists() else pd.DataFrame()
    if cur.empty:
        log("training_curves.csv 없음 -> fig01(학습 곡선) 건너뜀")
    else:
        fig, ax = plt.subplots(figsize=(7, 4))
        for i, (seed, g) in enumerate(cur.groupby("seed")):
            for kind, ls in [("train", "-"), ("valid", "--")]:
                gg = g[g["kind"] == kind]
                if len(gg):
                    ax.plot(gg["step"], gg["loss"], ls, color=list(PAL.values())[i], lw=1.5,
                            label=f"seed {seed} {kind}")
        ax.set(xlabel="학습 step", ylabel="MQLoss", title="TiDE 학습 곡선 (실선 train, 점선 2024 검증)")
        ax.legend(fontsize=8)
        fig.savefig(Fd / "fig01_training_curve.png"); plt.close(fig)

    # fig02 placebo coverage와 위양성률
    acc = pd.read_csv(R / "placebo_accuracy.csv")
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.8))
    x = np.arange(len(acc))
    for ax, (col, nominal, title) in zip(axes, [("cover80", 0.80, "80% 구간 coverage"),
                                               ("cover95", 0.95, "95% 구간 coverage"),
                                               ("false_shock_rate", None, "위양성률 (정상일에 '충격' 판정)")]):
        ax.bar(x, acc[col], color=PAL["blue"], width=0.55)
        if nominal:
            ax.axhline(nominal, color=PAL["text"], ls="--", lw=1)
            ax.text(len(acc) - 0.5, nominal, f" 목표 {nominal:.0%}", va="bottom", ha="right", fontsize=8, color=PAL["text2"])
            ax.set_ylim(0, 1.05)
        for xi, v in zip(x, acc[col]):
            ax.text(xi, v, f"{v:.1%}", ha="center", va="bottom", fontsize=9)
        ax.set_xticks(x, acc["split"].map({"train": "train 정상일", "validation": "2024 정상일"}))
        ax.set_title(title, fontsize=10)
    fig.suptitle("Placebo 점검: 기준선 예측구간이 믿을 만한가", fontsize=11)
    fig.savefig(Fd / "fig02_placebo_check.png"); plt.close(fig)

    # fig03 대표 이벤트 예시
    pe = pd.read_parquet(P["cache"] / "pred_events.parquet")
    ex_ids = []
    for lab in labels:
        g = main[(main["label"] == lab) & main["shock_detected"]]
        if g.empty:
            g = main[main["label"] == lab]
        ex_ids.append((lab, int(g.loc[g["cum_pct"].idxmin(), "event_id"])))
    n = len(ex_ids)
    fig, axes = plt.subplots(n, 1, figsize=(11, 2.8 * n))
    axes = np.atleast_1d(axes)
    for ax, (lab, eid) in zip(axes, ex_ids):
        g = pe[pe["wid"] == eid].sort_values("step")
        r = main[main["event_id"] == eid].iloc[0]
        t = ds_to_clock(g["ds"].values)
        L = int(r["event_steps_used"])
        c = LABEL_COLOR[lab]
        ax.fill_between(t, g["lo95"], g["hi95"], color=PAL["blue"], alpha=0.15, lw=0, label="95% 구간")
        ax.fill_between(t, g["lo80"], g["hi80"], color=PAL["blue"], alpha=0.25, lw=0, label="80% 구간")
        ax.plot(t, g["yhat"], color=PAL["blue"], lw=1.5, label="기준선(반사실)")
        ax.plot(t, g["y"], color=PAL["text"], lw=1.2, label="실제")
        ax.axvspan(t[0], t[L - 1], color=c, alpha=0.12, lw=0)
        rec_end = min(len(t) - 1, L - 1 + mrec * NB)
        ax.axvline(t[rec_end], color=PAL["text2"], lw=1, ls=":")
        ax.text(t[rec_end], ax.get_ylim()[1], f" 회복 관찰 끝(m={mrec}일)", va="top", fontsize=8, color=PAL["text2"])
        ax.text(t[0], ax.get_ylim()[1], f" 이벤트 구간", va="top", fontsize=8, color=PAL["text2"])
        ax.set_title(f"{lab} | {r['station']} | 시작 {r['origin_date']} | 누적 {r['cum_pct']:+.1%}, "
                     f"회복 {r[f'rec_hours_m{mrec}']:.0f}시간{' (미회복)' if r[f'rec_censored_m{mrec}'] else ''}",
                     fontsize=10, loc="left")
        ax.set_ylabel("이용객(명)")
    axes[0].legend(ncol=4, fontsize=8, loc="upper right")
    fig.tight_layout()
    fig.savefig(Fd / "fig03_event_examples.png"); plt.close(fig)

    # fig04 이벤트 시간 경로 (작은 그림 여러 개) + placebo 2.5~97.5% 띠 (정상일 n개 평균의 부트스트랩)
    traj = pd.read_csv(R / "event_trajectory.csv")
    band = pd.read_csv(R / "placebo_band_by_label.csv")
    ncol = 2
    nrow = int(np.ceil(len(labels) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(12, 3.2 * nrow), sharey=True)
    axes = np.atleast_1d(axes).ravel()
    for ax, lab in zip(axes, labels):
        g = traj[(traj["label"] == lab) & (traj["count"] >= 5)]
        days = g["step"] / NB
        bd = band[band["label"] == lab]
        ax.fill_between(bd["step"] / NB, bd["lo"] * 100, bd["hi"] * 100, color=PAL["text2"], alpha=0.18, lw=0,
                        label=f"정상일 {int(bd['n'].iloc[0])}개 평균의 95% 범위")
        ax.axhline(0, color=PAL["text2"], lw=0.8)
        ax.plot(days, g["mean"] * 100, color=LABEL_COLOR[lab], lw=1.6, label="평균 차이 (합계 비율)")
        ax.set_title(f"{lab} (n={int(main[main['label'] == lab].shape[0])})", fontsize=10, loc="left")
        ax.set_xlabel("이벤트 시작 후 일수")
    for ax in axes[len(labels):]:
        ax.set_visible(False)
    axes[0].set_ylabel("(실제-기준선)/기준선, %")
    axes[0].legend(fontsize=8)
    fig.suptitle("이벤트 시작 후 이용객 차이의 평균 경로 (회색 띠 밖이면 정상일 변동으로 설명되지 않는 차이)", fontsize=11)
    fig.tight_layout()
    fig.savefig(Fd / "fig04_event_trajectory.png"); plt.close(fig)

    # fig05 유형 x 시간대 히트맵 (발산형: 빨강=감소, 회색=0, 파랑=증가)
    prof = pd.read_csv(R / "timebin_profile.csv", index_col=0).reindex(labels)
    cmap = mcolors.LinearSegmentedColormap.from_list("div", [PAL["red"], PAL["gray"], PAL["blue"]])
    vmax = np.nanmax(np.abs(prof.values)) * 100 if prof.size else 1
    fig, ax = plt.subplots(figsize=(13, 0.6 * len(labels) + 1.6))
    im = ax.imshow(prof.values * 100, cmap=cmap, vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(NB), [b.replace("before_06", "~06").replace("h", "").replace("_", "-") for b in BINS],
                  rotation=45, fontsize=8)
    ax.set_yticks(range(len(labels)), labels)
    for i in range(prof.shape[0]):
        for j in range(prof.shape[1]):
            v = prof.values[i, j] * 100
            if np.isfinite(v):
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=7, color=PAL["text"])
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="평균 차이 (%)", shrink=0.8)
    ax.set_title("이벤트 구간 시간대별 평균 차이 (%) — 빨강 감소, 파랑 증가", fontsize=11, loc="left")
    fig.savefig(Fd / "fig05_timebin_heatmap.png"); plt.close(fig)

    # fig06 역 유형별 누적 충격 (점 + cluster bootstrap 95% CI), 작은 그림 여러 개
    bg = pd.read_csv(R / "event_summary_by_group.csv")
    fig, axes = plt.subplots(1, len(labels), figsize=(3.2 * len(labels), 3.6), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, lab in zip(axes, labels):
        g = bg[bg["label"] == lab].set_index("group").reindex(GROUP_ORDER).dropna(subset=["cum_pct_mean"])
        yy = np.arange(len(g))
        ax.errorbar(g["cum_pct_mean"] * 100, yy,
                    xerr=[(g["cum_pct_mean"] - g["ci_lo"]) * 100, (g["ci_hi"] - g["cum_pct_mean"]) * 100],
                    fmt="o", color=LABEL_COLOR[lab], ms=7, capsize=3, lw=1.5)
        ax.axvline(0, color=PAL["text2"], lw=0.8)
        ax.set_yticks(yy, [f"{i}\n(n={int(n)})" for i, n in zip(g.index, g["n"])], fontsize=8)
        ax.set_title(lab, fontsize=10)
        ax.set_xlabel("누적 차이 (%)")
    fig.suptitle("역 유형별 누적 충격 (점: 평균, 선: 95% CI)", fontsize=11)
    fig.tight_layout()
    fig.savefig(Fd / "fig06_shock_by_group.png"); plt.close(fig)

    # fig07 회복 시간 분포 + m 민감도
    sens = pd.read_csv(R / "recovery_sensitivity.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    rec_ok = main["shock_detected"] & ~main[f"rec_censored_m{mrec}"].astype(bool)
    data = [main[(main["label"] == l) & rec_ok][f"rec_hours_m{mrec}"].dropna().values for l in labels]
    bp = axes[0].boxplot(data, vert=True, patch_artist=True, widths=0.5, showfliers=False)
    for patch, l in zip(bp["boxes"], labels):
        patch.set_facecolor(LABEL_COLOR[l]); patch.set_alpha(0.5); patch.set_edgecolor(PAL["text2"])
    for med in bp["medians"]:
        med.set_color(PAL["text"])
    axes[0].set_xticks(range(1, len(labels) + 1), labels, fontsize=9)
    axes[0].set_ylabel("이벤트 종료 후 회복까지 시간")
    cens = sens[sens["m_days"] == mrec].set_index("label").reindex(labels)["censored_rate"]
    for i, (l, cr) in enumerate(cens.items()):
        axes[0].text(i + 1, axes[0].get_ylim()[1], f"미회복 {cr:.0%}" if np.isfinite(cr) else "",
                     ha="center", va="top", fontsize=8, color=PAL["text2"])
    axes[0].set_title(f"회복 시간 분포 (충격 감지 후 관찰 기간 안에 회복한 이벤트, m={mrec}일)", fontsize=10, loc="left")
    for l in labels:
        g = sens[sens["label"] == l]
        axes[1].plot(g["m_days"], g["rec_hours_median"], "-o", color=LABEL_COLOR[l], ms=8, label=l)
    axes[1].set_xticks(cfg["recovery_days"])
    axes[1].set(xlabel="회복 관찰 기간 m (일)", ylabel="회복 시간 중앙값 (회복한 이벤트)")
    axes[1].set_title("m 민감도 (선이 평평하면 m 선택에 덜 좌우됨)", fontsize=10, loc="left")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(Fd / "fig07_recovery.png"); plt.close(fig)

    # fig08 코로나 전/후 누적 충격
    per = pd.read_csv(R / "event_summary_by_period.csv")
    per = per[per["period"].isin(["pre_covid", "post_covid"])]
    if not per.empty:
        fig, ax = plt.subplots(figsize=(8, 0.7 * len(labels) + 1.5))
        for k, (pname, mk, col) in enumerate([("pre_covid", "o", PAL["blue"]), ("post_covid", "s", PAL["orange"])]):
            g = per[per["period"] == pname].set_index("label").reindex(labels)
            yy = np.arange(len(labels)) + (k - 0.5) * 0.25
            ax.errorbar(g["cum_pct_mean"] * 100, yy,
                        xerr=[(g["cum_pct_mean"] - g["ci_lo"]) * 100, (g["ci_hi"] - g["cum_pct_mean"]) * 100],
                        fmt=mk, color=col, ms=7, capsize=3, lw=1.5,
                        label={"pre_covid": "코로나 전 (~2020-01)", "post_covid": "코로나 후 (2022-05~)"}[pname])
        ax.axvline(0, color=PAL["text2"], lw=0.8)
        ax.set_yticks(range(len(labels)), labels)
        ax.set_xlabel("누적 차이 (%)")
        ax.set_title("코로나 전/후 누적 충격 비교 (95% CI)", fontsize=11, loc="left")
        ax.legend(fontsize=8)
        fig.savefig(Fd / "fig08_pre_post_covid.png"); plt.close(fig)

    # fig09 이벤트 vs 짝지은 정상일 (한국어판 + 발표용 영어판)
    plot_fig09(plt, R, Fd, labels)

    # fig10 2025 test: 정상일 성능 train/2024/2025 비교 + 2025 이벤트 vs 2025 정상일
    tf = R / f"event_summary{TEST_SFX}.csv"
    if tf.exists():
        acc_all = pd.read_csv(R / f"placebo_accuracy{TEST_SFX}.csv")
        bt = pd.read_csv(tf)
        tl = [l for l in LABEL_COLOR if l in set(bt["label"])]
        bt = bt.set_index("label").reindex(tl)
        names = acc_all["split"].map({"train": "train", "validation": "2024", "test": "2025"}).values
        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        x = np.arange(len(acc_all))
        for ax, (col, title) in zip(axes[:2], [("wape_day1", "정상일 하루 오차율 (WAPE)"),
                                              ("false_shock_rate", "정상일 '충격' 오판 비율")]):
            ax.bar(x, acc_all[col] * 100, color=[PAL["blue"], PAL["blue"], PAL["orange"]][:len(x)], width=0.55)
            for xi, v in zip(x, acc_all[col]):
                ax.text(xi, v * 100, f"{v:.1%}", ha="center", va="bottom", fontsize=9)
            ax.set_xticks(x, names)
            ax.set_ylabel("%")
            ax.set_title(title, fontsize=10, loc="left")
        xx = np.arange(len(tl))
        axes[2].bar(xx - 0.2, bt["shock_rate"], 0.4, color=[LABEL_COLOR[l] for l in tl], label="2025 이벤트")
        axes[2].bar(xx + 0.2, bt["match_false_shock_mean"], 0.4, color=PAL["text2"], alpha=0.5,
                    label="짝지은 2025 정상일")
        for xi, (a, b, n) in enumerate(zip(bt["shock_rate"], bt["match_false_shock_mean"], bt["n_station_events"])):
            axes[2].text(xi - 0.2, a, f"{a:.0%} (n={int(n)})", ha="center", va="bottom", fontsize=7)
        axes[2].set_xticks(xx, tl, fontsize=8)
        axes[2].set_title("2025 '충격' 판정 비율: 이벤트 vs 정상일", fontsize=10, loc="left")
        axes[2].legend(fontsize=8)
        fig.suptitle("2025 test: 모델이 처음 보는 해에서의 기준선 성능과 충격", fontsize=11)
        fig.tight_layout()
        fig.savefig(Fd / "fig10_test2025.png"); plt.close(fig)
    log(f"plots saved to {Fd}")


# ============================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["prep", "train", "predict", "evaluate", "plot", "all"])
    ap.add_argument("--quick", action="store_true", help="6개 역·짧은 학습으로 코드 점검")
    ap.add_argument("--use-test", action="store_true",
                    help="--stage predict와 함께: 2025 창(이벤트·직전·정상일)만 예측 (마지막에 한 번만)")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--max-steps", type=int, default=None)
    ap.add_argument("--accelerator", default="auto", help="auto / gpu / cpu")
    a = ap.parse_args()
    if a.use_test and a.stage != "predict":
        ap.error("--use-test는 --stage predict와만 쓴다 (2025 창만 예측). evaluate·plot은 --use-test 없이 돌리면 "
                 "2025 예측 파일이 있을 때 자동으로 2025 결과도 낸다.")

    cfg = dict(DEFAULT_CFG)
    if a.quick:
        cfg.update(QUICK_OVERRIDE)
    if a.seeds:
        cfg["seeds"] = a.seeds
    if a.max_steps:
        cfg["max_steps"] = a.max_steps
    P = paths(a.quick)

    cfg_file = P["res"] / "run_config.json"
    if a.stage in ("prep", "all"):
        info = dict(cfg=cfg, python=platform.python_version(), started=time.strftime("%Y-%m-%d %H:%M:%S"),
                    use_test=a.use_test, H=horizon(cfg), input_size=input_size(cfg))
        try:
            import neuralforecast
            import torch
            info.update(neuralforecast=neuralforecast.__version__, torch=torch.__version__,
                        cuda=torch.cuda.is_available())
        except ImportError:
            pass
        cfg_file.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    elif cfg_file.exists():
        # 이후 단계는 prep 때 설정을 그대로 쓴다. prep 뒤에 새로 생긴 설정(placebo 등)은 기본값으로 채운다.
        cfg = {**cfg, **json.loads(cfg_file.read_text(encoding="utf-8"))["cfg"]}
        if a.seeds:
            cfg["seeds"] = a.seeds
        if a.max_steps:
            cfg["max_steps"] = a.max_steps

    t0 = time.time()
    if a.stage in ("prep", "all"):
        stage_prep(cfg, P)
    if a.stage in ("train", "all"):
        stage_train(cfg, P, a.accelerator)
    if a.stage in ("predict", "all"):
        stage_predict(cfg, P, a.use_test)
    if a.stage in ("evaluate", "all"):
        stage_evaluate(cfg, P)
    if a.stage in ("plot", "all"):
        stage_plot(cfg, P)
    log(f"total {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
