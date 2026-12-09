"""SARIMAX 반사실(counterfactual) 기준선으로 극한기후 충격·회복 분석 — TiDE와 같은 틀

TiDE(scripts/tide_counterfactual.py)와 비교하려고 모델 부분(학습·예측)만 SARIMAX로 바꾸고,
나머지는 TiDE 코드를 그대로 불러 쓴다. 그래서 아래 항목은 TiDE와 같다.
    - 입력 자료와 가공: model_input_53_hourly. after_24는 h23_24에 합쳐 하루 19칸, 이용객은 log1p.
    - 이벤트 목록과 분석 포함/제외 규칙: results/extreme_event_episodes.csv, include_main 등.
    - 학습 가리기: 이벤트+회복 구간, covid·mers·파업·집회·역별 가리기, 남은 0값.
    - 예측 시점과 길이: 이벤트 시작일의 첫 시간대에서, 이벤트 최대 7일 + 회복 m일 앞까지.
      m은 주 분석 2일, 민감도 1/2/3일.
    - placebo: 같은 난수 시드라 TiDE와 같은 정상일 창을 쓴다. 이벤트 직전 7일 적합도, 짝지은 정상일 비교도 같다.
    - 충격·회복 지표, 요약 표, 그림, 팀 공통 예측 형식
      (station, event_id, date, time_bin, step, phase, y, yhat, lo/hi 80·95).
    - 2014~2023으로 학습한다. 2025 test는 --use-test일 때 한 번만 돌린다.

SARIMAX 부분: 이전 SARIMAX(notebooks/03_sarimax, 04_event_baseline, 04b_event_baseline_53)와 같은 모형
    - 차수: (1,0,1)(1,1,1,7), 일 단위. lbfgs, maxiter 1000.
    - 외생변수: STEP_COLS(fare_2015, fare_2023, fare_2025, climate_card) + SEASON_COLS(summer_vacation)
                + 역별 계단 더미 STATION_STEP_53[역] (여기까지 이전 SARIMAX와 같음)
                + 공휴일 더미 holiday, labor_day, myeongjeol_pm2 (추가). 날씨·특보는 넣지 않는다.
                이전 모형은 공휴일을 y 결측으로 가리고 평가에서도 뺐지만, TiDE 틀은 예측 창 안의 공휴일도
                평가하므로 공휴일 효과가 없으면 공휴일이 충격으로 잡힌다. 그래서 TiDE처럼 변수로 넣는다.
                학습 기간에 값이 변하지 않는 열(예: fare_2025)은 이전 노트북처럼 뺀다.
    - 가리기: covid, mers, strike, rally_cityhall, alert_unknown, mask_nowon, mask_chungmuro 날짜는
              y를 결측으로 둔다(공휴일 3종은 변수로 넣었으므로 가리지 않음).
              요일 효과는 계절 차분(주기 7)이, 코로나 뒤 수준 변화는 차분이 흡수한다. 이전 모형과 같다.
    - 시간대 처리: 이전 모형은 하루 합계 하나였다. 여기서는 외생변수를 바꾸지 않으려고
      19개 시간대마다 '그 시간대의 일별 시계열'에 같은 모형을 따로 적합한다(역 53 × 시간대 19 = 1007개 모형).
      하루 안의 모양은 시간대별 모형이 각자 가지므로 시간대 더미를 넣을 필요가 없다.
    - 학습: 2014~2023. 위 가리기 날짜와 TiDE의 학습 가리기(이벤트+회복 구간, 0값)는 결측으로 둔다.
    - 예측: 계수를 고정하고 2014~2025 전체에 칼만 필터를 돌린다. 가리기 날짜·0값만 결측이고,
            이벤트 구간은 실제값을 쓴다. 이벤트 시작일 직전까지의 상태에서 앞으로 예측하므로 누수가 없다.
            예측구간은 로그 공간 정규분포의 80%·95% 구간을 expm1로 되돌린 것이다.
    - seed가 없으므로 seed 간 변동(median_seed_sd)은 0이다.

ACF/PACF (--stage acf, all에 포함)
    figures/sarimax_cf/fig_acf01_hourly.png      시간대 원시계열(log1p, 2014~2019): 하루 19칸과 1주 133칸 주기
    figures/sarimax_cf/fig_acf02_daily_bin.png   시간대별 일별 계열: 원계열과 계절 차분(1-B^7) 뒤
    figures/sarimax_cf/fig_acf03_resid.png       적합된 SARIMAX 잔차
    figures/sarimax_cf/fig_acf04_resid_heat.png  전 역 × 시간대 잔차 ACF(시차 1, 7)와 Ljung-Box p
    results/sarimax_cf/resid_diagnostics.csv     역 × 시간대 잔차 ACF, Ljung-Box(시차 14) p

출력
    results/sarimax_cf/   TiDE와 같은 이름의 표들, fit_info.csv, sarima_params.csv,
                          팀 공통 형식 sarimax_event_predictions.csv.gz
    figures/sarimax_cf/   TiDE와 같은 그림(fig01 학습 곡선은 없음)과 ACF/PACF 그림
    data/interim/sarimax_cf/  중간 파일 (git에 넣지 않음)

실행 (저장소 루트에서)
    python scripts/sarimax_counterfactual.py --stage all --quick   # 6개 역으로 코드 점검
    python scripts/sarimax_counterfactual.py --stage all           # 본 실행 (53개 역)
    python scripts/sarimax_counterfactual.py --stage acf           # 단계별: prep / fit / acf / predict / evaluate / plot
    python scripts/sarimax_counterfactual.py --stage predict --use-test   # 모든 설정을 확정한 뒤 2025 test (한 번만)
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import platform
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import tide_counterfactual as tc  # noqa: E402  (준비·평가·그림을 그대로 쓴다)

NB, BINS, log = tc.NB, tc.BINS, tc.log
Z80, Z95 = 1.2815515655446004, 1.959963984540054

# ---- 이전 SARIMAX와 같은 설정 (notebooks/00_settings.ipynb)
STEP_COLS = ["fare_2015", "fare_2023", "fare_2025", "climate_card"]
SEASON_COLS = ["summer_vacation"]
STATION_STEP = {"서울대입구": "sillim_line", "신사": "sinbundang_ext"}
STATION_STEP_53 = {**STATION_STEP, "수유": "uisin_line", "미아사거리": "uisin_line", "강남": "line9_phase2",
                   "신림": "sillim_line", "동대문역사문화공원": "ddp_open", "잠실": "lotte_world_mall"}
DAY_COLS = ["holiday", "labor_day", "myeongjeol_pm2"]        # 공휴일 더미 (이전 모형은 가렸고, 여기서는 외생변수)
SARIMAX_CFG = dict(order=(1, 0, 1), seasonal_order=(1, 1, 1, 7), fit_method="lbfgs", fit_maxiter=1000)

REP_STATIONS = ["시청", "강남", "신촌", "수유"]               # ACF/PACF 그림의 대표 역
REP_BINS = ["h08_09", "h18_19"]                            # 대표 시간대 (출근·퇴근)
LB_LAG = 14


def paths(quick: bool) -> dict:
    sfx = "_quick" if quick else ""
    p = dict(res=ROOT / "results" / f"sarimax_cf{sfx}", fig=ROOT / "figures" / f"sarimax_cf{sfx}",
             cache=ROOT / "data" / "interim" / f"sarimax_cf{sfx}")
    for v in p.values():
        v.mkdir(parents=True, exist_ok=True)
    return p


def exog_cols(station: str) -> list[str]:
    return (STEP_COLS + SEASON_COLS + ([STATION_STEP_53[station]] if station in STATION_STEP_53 else [])
            + DAY_COLS)


def day_masked(g: pd.DataFrame) -> np.ndarray:
    """가리기 날짜(covid·mers·파업·집회·역별 가리기) 또는 0값 -> True"""
    return (g["nonweather_mask"].values > 0) | (g["zero_mask"].values > 0)


def bin_series(g: pd.DataFrame, b: int) -> pd.DataFrame:
    """역 하나 패널 -> 시간대 b의 일별 계열 (날짜 순)"""
    return g[g["bin_idx"] == b].sort_values("ds").reset_index(drop=True)


def make_model(y, X, scfg):
    from statsmodels.tsa.statespace.sarimax import SARIMAX
    return SARIMAX(y, exog=X, order=scfg["order"], seasonal_order=scfg["seasonal_order"])


# ============================================================== 2) fit
def fit_station(args):
    """역 하나: 시간대 19개 각각 일별 SARIMAX 적합. 결과는 dict 목록으로 돌려준다."""
    station, g, cfg, scfg = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    out = []
    train_end = pd.Timestamp(cfg["train_end"])
    for b in range(NB):
        t0 = time.time()
        s = bin_series(g, b)
        train = (s["date"] <= train_end).values
        y = s["y"].values.astype(float).copy()
        y[day_masked(s) | (s["available_mask"].values <= 0)] = np.nan   # 이전 가리기 + TiDE 학습 가리기
        cols = exog_cols(station)
        Xtr = s.loc[train, cols].astype(float)
        drop = [c for c in cols if Xtr[c].nunique() <= 1]               # 학습 기간에 변화 없는 더미는 뺀다
        cols = [c for c in cols if c not in drop]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mod = make_model(y[train], s.loc[train, cols].astype(float).values if cols else None, scfg)
            res = mod.fit(method=scfg["fit_method"], maxiter=scfg["fit_maxiter"], disp=False)
            conv = bool(res.mle_retvals.get("converged", False)) if res.mle_retvals else None
            note = ""
            if not conv:                                                 # 미수렴: 찾은 값에서 한 번 더
                res2 = mod.fit(start_params=res.params, method="nm", maxiter=3000, disp=False)
                res2 = mod.fit(start_params=res2.params, method=scfg["fit_method"], maxiter=scfg["fit_maxiter"],
                               disp=False)
                if res2.llf >= res.llf:
                    res = res2
                conv = bool(res.mle_retvals.get("converged", False)) if res.mle_retvals else None
                note = "retry"
        # 잔차 진단 (계절 차분 초기화 2주 제외, 결측 제외)
        r = pd.Series(res.resid)[2 * scfg["seasonal_order"][3]:]
        r = r[np.isfinite(y[train][2 * scfg["seasonal_order"][3]:])]
        diag = resid_diag(r.values)
        info = dict(station=station, time_bin=BINS[b], seconds=round(time.time() - t0, 1),
                    n_train_days=int(train.sum()), n_obs_days=int(np.isfinite(y[train]).sum()),
                    exog=",".join(cols), dropped=",".join(drop), aic=float(res.aic), llf=float(res.llf),
                    converged=conv, note=note, resid_sd=float(np.nanstd(r.values)), **diag)
        out.append(dict(station=station, bin=b, cols=cols, params=np.asarray(res.params),
                        param_names=list(res.model.param_names), info=info))
    return out


def resid_diag(r: np.ndarray) -> dict:
    from statsmodels.stats.diagnostic import acorr_ljungbox
    from statsmodels.tsa.stattools import acf
    a = acf(r, nlags=14, fft=True)
    lb = acorr_ljungbox(r, lags=[LB_LAG], model_df=0)
    return dict(resid_acf1=float(a[1]), resid_acf7=float(a[7]), resid_acf14=float(a[14]),
                lb_stat=float(lb["lb_stat"].iloc[0]), lb_p=float(lb["lb_pvalue"].iloc[0]))


def run_pool(fn, jobs, workers, desc):
    out = []
    t0 = time.time()
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, r in enumerate(ex.map(fn, jobs)):
                out.append(r)
                log(f"  {desc} {i + 1}/{len(jobs)} ({(time.time() - t0) / 60:.1f} min)")
    else:
        for i, j in enumerate(jobs):
            out.append(fn(j))
            log(f"  {desc} {i + 1}/{len(jobs)} ({(time.time() - t0) / 60:.1f} min)")
    return out


def stage_fit(cfg, scfg, P, workers):
    panel = pd.read_parquet(P["cache"] / "panel.parquet")
    for c in DAY_COLS + STEP_COLS + SEASON_COLS + sorted(set(STATION_STEP_53.values())) + ["nonweather_mask"]:
        assert c in panel.columns, c
    stations = sorted(panel["station"].unique())
    log(f"fit SARIMAX {scfg['order']}x{scfg['seasonal_order']} (daily, per time bin) "
        f"on {len(stations)} stations x {NB} bins, workers {workers}")
    t0 = time.time()
    res = run_pool(fit_station, [(s, g, cfg, scfg) for s, g in panel.groupby("station")], workers, "fit")
    fits = [f for r in res for f in r]
    with open(P["cache"] / "fits.pkl", "wb") as f:
        pickle.dump(fits, f)
    info = pd.DataFrame([f["info"] for f in fits])
    info.to_csv(P["res"] / "fit_info.csv", index=False, encoding="utf-8-sig")
    info[["station", "time_bin", "resid_acf1", "resid_acf7", "resid_acf14", "lb_stat", "lb_p"]] \
        .to_csv(P["res"] / "resid_diagnostics.csv", index=False, encoding="utf-8-sig")
    pd.DataFrame([dict(station=f["station"], time_bin=BINS[f["bin"]], param=n, value=v)
                  for f in fits for n, v in zip(f["param_names"], f["params"])]) \
        .to_csv(P["res"] / "sarima_params.csv", index=False, encoding="utf-8-sig")
    # TiDE 그림 코드가 읽는 학습 곡선 파일 (SARIMAX는 없음 -> 빈 표, 그림 생략)
    pd.DataFrame(columns=["seed", "step", "kind", "loss"]).to_csv(P["res"] / "training_curves.csv", index=False)
    log(f"fit done in {(time.time() - t0) / 60:.1f} min | converged {info['converged'].mean():.1%} | "
        f"Ljung-Box p<0.05 {(info['lb_p'] < 0.05).mean():.1%}")


# ============================================================== 3) predict
def forecast_station(args):
    """역 하나의 모든 창(key, origin_ds)을 예측. 반환: unique_id, ds, yhat, lo80, hi80, lo95, hi95 (명)"""
    station, fits, g, windows, H, scfg = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    HD = int(np.ceil(H / NB))
    T = int(g["ds"].max()) + 1
    o = windows["origin_ds"].values.astype(int)
    assert (o % NB == 0).all(), "예측 시점은 하루의 첫 시간대여야 함"
    keys = windows["key"].values
    rows = []
    for f in fits:
        b = f["bin"]
        s = bin_series(g, b)
        y = s["y"].values.astype(float).copy()
        y[day_masked(s)] = np.nan                       # 예측 입력: 가리기 날짜·0값만 결측, 이벤트 구간은 실제값
        X = s[f["cols"]].astype(float).values if f["cols"] else None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            mod = make_model(y, X, scfg)
            fr = mod.filter(f["params"])
        nexog = len(f["cols"])
        beta = np.asarray(f["params"][:nexog])
        xb = X @ beta if nexog else np.zeros(len(s))
        Zm, Tm, R, Q, Hc = (ssm_mat(mod, k) for k in ["design", "transition", "selection", "state_cov", "obs_cov"])
        RQR = R @ Q @ R.T
        obs = float(Hc[0, 0])
        day_of = {int(d): i for i, d in enumerate(s["ds"].values // NB)}
        d0 = np.array([day_of[x // NB] for x in o])
        a = fr.predicted_state[:, d0].T.copy()                       # 시점 d0의 상태 예측(d0-1까지 정보)
        Pc = np.moveaxis(fr.predicted_state_cov[:, :, d0], 2, 0).copy()
        del fr
        n = len(d0)
        mu = np.empty((n, HD))
        var = np.empty((n, HD))
        for h in range(HD):
            mu[:, h] = a @ Zm[0]
            var[:, h] = np.einsum("i,nij,j->n", Zm[0], Pc, Zm[0]) + obs
            a = a @ Tm.T
            Pc = Tm @ Pc @ Tm.T + RQR
        for j in range(n):
            hh = min(HD, len(s) - d0[j])
            idx = np.arange(d0[j], d0[j] + hh)
            ds = s["ds"].values[idx]
            keep = (ds < o[j] + H) & (ds < T)
            m = (xb[idx] + mu[j, :hh])[keep]
            sd = np.sqrt(var[j, :hh])[keep]
            rows.append(pd.DataFrame({"unique_id": keys[j], "ds": ds[keep], "yhat": np.expm1(m),
                                      "lo80": np.expm1(m - Z80 * sd), "hi80": np.expm1(m + Z80 * sd),
                                      "lo95": np.expm1(m - Z95 * sd), "hi95": np.expm1(m + Z95 * sd)}))
    if not rows:
        return None
    return pd.concat(rows, ignore_index=True).sort_values(["unique_id", "ds"]).reset_index(drop=True)


def ssm_mat(mod, name):
    """상태공간 행렬 (시간에 따라 안 변하는 것만). statsmodels는 2차원 또는 3차원으로 준다."""
    m = np.asarray(mod.ssm[name])
    if m.ndim == 3:
        assert m.shape[2] == 1, f"{name}이 시간에 따라 변함"
        m = m[:, :, 0]
    return m


def predict_windows(windows, panel, fits, cfg, scfg, workers):
    H = tc.horizon(cfg)
    fit_by = {}
    for f in fits:
        fit_by.setdefault(f["station"], []).append(f)
    jobs = [(s, fit_by[s], panel[panel["station"] == s], w, H, scfg) for s, w in windows.groupby("station")]
    out = [p for p in run_pool(forecast_station, jobs, workers, "predict") if p is not None]
    pred = pd.concat(out, ignore_index=True)
    pred["median_seed_sd"] = 0.0                                # seed 없음
    return pred


def stage_predict(cfg, scfg, P, use_test, workers):
    meta = json.loads((P["cache"] / "meta.json").read_text(encoding="utf-8"))
    panel = pd.read_parquet(P["cache"] / "panel.parquet")
    ev = pd.read_csv(P["res"] / "event_list_used.csv")
    with open(P["cache"] / "fits.pkl", "rb") as f:
        fits = pickle.load(f)
    if use_test:
        guard = P["res"] / "test2025_run_info.json"
        if guard.exists():
            raise SystemExit(f"2025 test는 이미 실행됨 ({guard}). 다시 돌리려면 이 파일을 지우고 이유를 기록할 것.")
        guard.write_text(json.dumps(dict(run_at=time.strftime("%Y-%m-%d %H:%M:%S")), ensure_ascii=False),
                         encoding="utf-8")
    rng = np.random.default_rng(2024)                           # TiDE와 같은 시드 -> 같은 placebo 창

    sel = ev["include_main"] | (ev["include_test"] & use_test)
    evw = ev[sel].copy()
    evw["key"] = "E" + evw["event_id"].astype(str)
    log(f"predict events: {len(evw)} windows")
    pe = predict_windows(evw[["key", "station", "origin_ds"]], panel, fits, cfg, scfg, workers)
    pe = tc.attach_actuals(pe, evw.rename(columns={"event_id": "wid"}), panel, meta, "event")
    pe.to_parquet(P["cache"] / "pred_events.parquet", index=False)

    pw = tc.make_pre_windows(panel, cfg, meta, evw)
    pw["key"] = "B" + pw["event_id"].astype(str)
    pw.to_csv(P["res"] / "pre_event_list.csv", index=False, encoding="utf-8-sig")
    log(f"predict pre-event: {len(pw)} windows")
    pb = predict_windows(pw[["key", "station", "origin_ds"]], panel, fits, cfg, scfg, workers)
    pb = tc.attach_actuals(pb, pw.rename(columns={"event_id": "wid"}), panel, meta, "pre_event")
    pb.to_parquet(P["cache"] / "pred_pre.parquet", index=False)

    pl = tc.make_placebo(panel, cfg, meta, ev, rng)
    pl["key"] = "P" + pl["placebo_id"].astype(str)
    pl.to_csv(P["res"] / "placebo_list.csv", index=False, encoding="utf-8-sig")
    log(f"predict placebo: {len(pl)} windows")
    pp = predict_windows(pl[["key", "station", "origin_ds"]], panel, fits, cfg, scfg, workers)
    pp = tc.attach_actuals(pp, pl.rename(columns={"placebo_id": "wid"}), panel, meta, "placebo")
    pp.to_parquet(P["cache"] / "pred_placebo.parquet", index=False)

    shared = pe[["station", "wid", "date", "time_bin", "step", "phase", "y", "yhat", "lo80", "hi80", "lo95", "hi95"]]
    shared.rename(columns={"wid": "event_id"}).to_csv(P["res"] / "sarimax_event_predictions.csv.gz", index=False,
                                                      encoding="utf-8-sig")
    log("predict done")


# ============================================================== ACF / PACF
def interp_log(s: pd.DataFrame) -> pd.Series:
    """가리기·0값을 결측으로 두고 선형 보간한 log1p 계열 (ACF/PACF용)"""
    y = s["y"].astype(float).where(~day_masked(s))
    return y.interpolate(limit_direction="both")


def stage_acf(cfg, scfg, P):
    from statsmodels.graphics.tsaplots import plot_acf, plot_pacf
    plt = tc.setup_mpl()
    panel = pd.read_parquet(P["cache"] / "panel.parquet")
    stations = sorted(panel["station"].unique())
    reps = [s for s in REP_STATIONS if s in stations] or stations[:4]
    pre = panel[(panel["date"] >= "2014-01-08") & (panel["date"] <= "2019-12-31")]   # 코로나 전 연속 구간
    Fd = P["fig"]
    kw = dict(markersize=2, zero=False, auto_ylims=True)

    # 1) 시간대 원계열: 하루 19칸·1주 133칸 주기 확인
    fig, axes = plt.subplots(len(reps), 2, figsize=(13, 2.6 * len(reps)), squeeze=False)
    for i, st in enumerate(reps):
        y = interp_log(pre[pre["station"] == st].sort_values("ds").reset_index(drop=True))
        plot_acf(y, lags=2 * 7 * NB, ax=axes[i, 0], fft=True, **kw)
        plot_pacf(y, lags=7 * NB + NB, ax=axes[i, 1], method="ywm", **kw)
        for ax, nm in [(axes[i, 0], "ACF"), (axes[i, 1], "PACF")]:
            for L in [NB, 7 * NB, 14 * NB]:
                if L <= ax.get_xlim()[1]:
                    ax.axvline(L, color="tab:red", lw=0.6, ls="--")
            ax.set_title(f"{st} 시간대 계열 {nm} (log1p, 2014~2019; 빨간선 19=하루, 133=1주)", fontsize=9)
    fig.tight_layout()
    fig.savefig(Fd / "fig_acf01_hourly.png", dpi=130); plt.close(fig)

    # 2) 시간대별 일별 계열: 원계열 / 계절 차분(1-B^7)
    for bn in REP_BINS:
        b = BINS.index(bn)
        fig, axes = plt.subplots(len(reps), 4, figsize=(15, 2.5 * len(reps)), squeeze=False)
        for i, st in enumerate(reps):
            y = interp_log(bin_series(pre[pre["station"] == st], b))
            d7 = y.diff(7).dropna()
            plot_acf(y, lags=35, ax=axes[i, 0], **kw)
            plot_pacf(y, lags=35, ax=axes[i, 1], method="ywm", **kw)
            plot_acf(d7, lags=35, ax=axes[i, 2], **kw)
            plot_pacf(d7, lags=35, ax=axes[i, 3], method="ywm", **kw)
            for j, t in enumerate(["원계열 ACF", "원계열 PACF", "(1-B^7) ACF", "(1-B^7) PACF"]):
                axes[i, j].set_title(f"{st} {bn} 일별 {t}", fontsize=9)
                for L in [7, 14, 21, 28, 35]:
                    axes[i, j].axvline(L, color="tab:red", lw=0.5, ls=":")
        fig.tight_layout()
        fig.savefig(Fd / f"fig_acf02_daily_bin_{bn}.png", dpi=130); plt.close(fig)

    # 3) 적합 잔차
    with open(P["cache"] / "fits.pkl", "rb") as f:
        fits = {(x["station"], x["bin"]): x for x in pickle.load(f)}
    train_end = pd.Timestamp(cfg["train_end"])
    fig, axes = plt.subplots(len(reps), 2 * len(REP_BINS), figsize=(15, 2.5 * len(reps)), squeeze=False)
    for i, st in enumerate(reps):
        g = panel[panel["station"] == st]
        for k, bn in enumerate(REP_BINS):
            b = BINS.index(bn)
            ft = fits[(st, b)]
            s = bin_series(g, b)
            s = s[s["date"] <= train_end].reset_index(drop=True)
            y = s["y"].values.astype(float).copy()
            y[day_masked(s) | (s["available_mask"].values <= 0)] = np.nan
            X = s[ft["cols"]].astype(float).values if ft["cols"] else None
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                r = make_model(y, X, scfg).filter(ft["params"]).resid
            r = pd.Series(r)[14:][np.isfinite(y[14:])]
            plot_acf(r, lags=35, ax=axes[i, 2 * k], **kw)
            plot_pacf(r, lags=35, ax=axes[i, 2 * k + 1], method="ywm", **kw)
            lbp = ft["info"]["lb_p"]
            axes[i, 2 * k].set_title(f"{st} {bn} 잔차 ACF (LB{LB_LAG} p={lbp:.3f})", fontsize=9)
            axes[i, 2 * k + 1].set_title(f"{st} {bn} 잔차 PACF", fontsize=9)
    fig.suptitle(f"SARIMAX{scfg['order']}x{scfg['seasonal_order']} 학습 잔차 (2014~2023, 가린 날 제외)", fontsize=10)
    fig.tight_layout()
    fig.savefig(Fd / "fig_acf03_resid.png", dpi=130); plt.close(fig)

    # 4) 전 역 × 시간대 잔차 진단 히트맵
    dg = pd.read_csv(P["res"] / "resid_diagnostics.csv")
    fig, axes = plt.subplots(1, 3, figsize=(16, max(4, 0.22 * dg["station"].nunique() + 1.5)))
    for ax, col, cmap, vr in [(axes[0], "resid_acf1", "RdBu_r", (-0.3, 0.3)),
                              (axes[1], "resid_acf7", "RdBu_r", (-0.3, 0.3)),
                              (axes[2], "lb_p", "viridis", (0, 0.1))]:
        M = dg.pivot(index="station", columns="time_bin", values=col).reindex(columns=BINS)
        im = ax.imshow(M.values, aspect="auto", cmap=cmap, vmin=vr[0], vmax=vr[1])
        ax.set_xticks(range(NB)); ax.set_xticklabels(BINS, rotation=90, fontsize=6)
        ax.set_yticks(range(len(M))); ax.set_yticklabels(M.index, fontsize=6)
        ax.set_title({"resid_acf1": "잔차 ACF 시차 1", "resid_acf7": "잔차 ACF 시차 7",
                      "lb_p": f"Ljung-Box({LB_LAG}) p (0.1 이상은 같은 색)"}[col], fontsize=9)
        fig.colorbar(im, ax=ax, fraction=0.04)
    fig.tight_layout()
    fig.savefig(Fd / "fig_acf04_resid_heat.png", dpi=130); plt.close(fig)
    log(f"acf figures -> {Fd} | |resid acf1|<0.1 {(dg['resid_acf1'].abs() < 0.1).mean():.1%}, "
        f"|acf7|<0.1 {(dg['resid_acf7'].abs() < 0.1).mean():.1%}, LB p<0.05 {(dg['lb_p'] < 0.05).mean():.1%}")


# ============================================================== main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", default="all", choices=["prep", "fit", "acf", "predict", "evaluate", "plot", "all"])
    ap.add_argument("--quick", action="store_true", help="6개 역으로 코드 점검 (TiDE quick과 같은 설정)")
    ap.add_argument("--use-test", action="store_true", help="2025 test 이벤트도 예측 (마지막에 한 번만)")
    ap.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()

    cfg = dict(tc.DEFAULT_CFG)
    if a.quick:
        cfg.update(tc.QUICK_OVERRIDE)
    cfg["seeds"] = ["-"]                                        # TiDE 요약 문구용 (SARIMAX는 seed 없음)
    scfg = dict(SARIMAX_CFG)
    P = paths(a.quick)

    cfg_file = P["res"] / "run_config.json"
    if a.stage in ("prep", "all"):
        import statsmodels
        info = dict(model="SARIMAX (이전 모형 + 공휴일 더미, 시간대별 일 단위)", cfg=cfg, sarimax=scfg,
                    exog=dict(common=STEP_COLS + SEASON_COLS + DAY_COLS, station_step=STATION_STEP_53),
                    y_mask=tc.MASK_COLS + ["zero"],
                    python=platform.python_version(), statsmodels=statsmodels.__version__,
                    started=time.strftime("%Y-%m-%d %H:%M:%S"), use_test=a.use_test, H=tc.horizon(cfg))
        cfg_file.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    elif cfg_file.exists():
        saved = json.loads(cfg_file.read_text(encoding="utf-8"))
        cfg = {**cfg, **saved["cfg"]}

    t0 = time.time()
    if a.stage in ("prep", "all"):
        tc.stage_prep(cfg, P)
    if a.stage in ("fit", "all"):
        stage_fit(cfg, scfg, P, a.workers)
    if a.stage in ("acf", "all"):
        stage_acf(cfg, scfg, P)
    if a.stage in ("predict", "all"):
        stage_predict(cfg, scfg, P, a.use_test, a.workers)
    if a.stage in ("evaluate", "all"):
        tc.stage_evaluate(cfg, P)
        f = P["res"] / "summary.txt"
        txt = f.read_text(encoding="utf-8").replace("TiDE 반사실 기준선", "SARIMAX 반사실 기준선", 1)
        txt = txt.replace(", seed ['-']", f", SARIMAX {scfg['order']}x{scfg['seasonal_order']} 시간대별 일 단위", 1)
        f.write_text(txt, encoding="utf-8")
    if a.stage in ("plot", "all"):
        tc.stage_plot(cfg, P)
    log(f"total {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
