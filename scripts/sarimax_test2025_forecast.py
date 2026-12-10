"""SARIMAX 2025 test: (1) 2025년 실제값을 NaN으로 두고 1년을 한 번에 예측한 오차율, (2) 2025 placebo 검정

모형은 scripts/sarimax_counterfactual.py가 2014~2023으로 적합한 것을 그대로 쓴다(다시 학습하지 않음).
2024는 validation이므로 계수 추정에 쓰지 않는다. 같은 계수로 2024(validation)와 2025(test)를 똑같이 평가해 나란히 놓는다.

(1) 1년 한 번에 예측 (once)
    - 연도 Y의 y를 모두 NaN으로 두고, Y-1년 12-31까지의 상태(계수 고정)에서 Y년 전체를 예측한다.
      2025 예측의 상태에는 2024 실제값이 들어가지만(필터링), 계수는 2014~2023으로 정한 것이다.
    - 참고: 하루 앞 롤링(roll) = 같은 계수로 전날까지 실제값을 보며 하루 앞씩 예측.
    - 평가일: covid 등 가리기와 0값을 뺀 날. 공휴일은 변수로 넣었으므로 포함(공휴일 제외 값도 낸다).
    - 오차율: 원 단위 MAPE(%), WAPE(%), 시간대 단위와 하루 합(19칸 합) 단위. 95% 구간 포함률.

(2) 2025 placebo 검정 (반사실 틀, TiDE와 같은 지표)
    - 2025 정상일에서 가짜 이벤트를 뽑는다. 규칙은 validation placebo와 같다
      (길이는 주 분석 이벤트 길이 분포, 입력·확인 구간에 가리기·이벤트·명절 없음, 역 x 월마다 3개).
    - 가짜 이벤트의 위양성률·포함률·WAPE를 2024 validation placebo와 비교한다.
    - 2025 test 이벤트를 2025 placebo와 비교: 충격률(Fisher 단측), cum_pct(Mann-Whitney 단측),
      placebo cum_pct 하위 5%보다 낮은 이벤트 비율(효과가 없으면 약 5%).

출력 (results/sarimax_cf/): test2025_forecast_*.csv, test2025_placebo_*.csv
실행: python scripts/sarimax_test2025_forecast.py [--workers 10]
"""
from __future__ import annotations

import argparse
import json
import os
import pickle
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import sarimax_counterfactual as sc  # noqa: E402

tc = sc.tc
NB, BINS, log = sc.NB, sc.BINS, sc.log
YEARS = {2024: "validation", 2025: "test"}


# ============================================================== (1) 1년 한 번에 예측
def year_task(args):
    station, fits, g, scfg = args
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    out = []
    for f in fits:
        s = sc.bin_series(g, f["bin"])
        bad = sc.day_masked(s)
        y = s["y"].values.astype(float).copy()
        y[bad] = np.nan
        yr = s["date"].dt.year.values
        X = s[f["cols"]].astype(float).values if f["cols"] else None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            roll = sc.make_model(y, X, scfg).filter(f["params"]).forecasts[0]
            for Y in YEARS:
                sel = yr == Y
                fr = sc.make_model(np.where(yr >= Y, np.nan, y), X, scfg).filter(f["params"])
                m = fr.forecasts[0][sel]
                sd = np.sqrt(fr.forecasts_error_cov[0, 0][sel])
                out.append(pd.DataFrame({
                    "station": station, "year": Y, "date": s["date"].values[sel], "time_bin": BINS[f["bin"]],
                    "total": s["total"].values[sel], "eval": ~bad[sel],
                    "holiday_any": (s.loc[sel, sc.DAY_COLS].max(axis=1) > 0).values,
                    "event_window": s["event_mask"].values[sel] > 0,
                    "pred_once": np.expm1(m), "lo95": np.expm1(m - sc.Z95 * sd), "hi95": np.expm1(m + sc.Z95 * sd),
                    "pred_roll": np.expm1(roll[sel])}))
    return pd.concat(out, ignore_index=True)


def scores(d: pd.DataFrame, keys: list[str]) -> pd.DataFrame:
    rows = []
    for k, g in (d.groupby(keys, observed=True) if keys else [((), d)]):
        r = dict(zip(keys, k if isinstance(k, tuple) else (k,)))
        for mode in ["once", "roll"]:
            e = (g["total"] - g[f"pred_{mode}"]).abs()
            r[f"MAPE_{mode}"] = float((e / g["total"]).mean() * 100)
            r[f"WAPE_{mode}"] = float(e.sum() / g["total"].sum() * 100)
        if "lo95" in g:
            r["cover95_once"] = float(((g["total"] >= g["lo95"]) & (g["total"] <= g["hi95"])).mean())
        r["bias_once_pct"] = float((g["pred_once"].sum() / g["total"].sum() - 1) * 100)
        r["n"] = len(g)
        rows.append(r)
    return pd.DataFrame(rows)


def stage_year(P, panel, fits, scfg, workers):
    fit_by = {}
    for f in fits:
        fit_by.setdefault(f["station"], []).append(f)
    jobs = [(s, fit_by[s], g, scfg) for s, g in panel.groupby("station")]
    pred = pd.concat(sc.run_pool(year_task, jobs, workers, "year forecast"), ignore_index=True)
    pred["group"] = pred["station"].map(panel.drop_duplicates("station").set_index("station")["group"])
    pred.to_csv(P["res"] / "test2025_forecast_pred.csv.gz", index=False, encoding="utf-8-sig")

    ev = pred[pred["eval"]].copy()
    day = ev.groupby(["year", "station", "group", "date"]).agg(
        total=("total", "sum"), pred_once=("pred_once", "sum"), pred_roll=("pred_roll", "sum"),
        holiday_any=("holiday_any", "max"), event_window=("event_window", "max"),
        nb=("total", "size")).reset_index()
    day = day[day["nb"] == NB]                                  # 하루 합: 19칸이 모두 평가일인 날만
    rows = []
    for unit, d in [("시간대", ev), ("하루합", day)]:
        for sub, m in [("전체 평가일", np.ones(len(d), bool)), ("공휴일 제외", ~d["holiday_any"].values),
                       ("이벤트·회복 구간", d["event_window"].values), ("이벤트·회복 제외", ~d["event_window"].values)]:
            for keys in (["year"], ["year", "group"]):
                s_ = scores(d[m], keys)
                s_.insert(0, "구간", sub)
                s_.insert(0, "단위", unit)
                rows.append(s_)
    S = pd.concat(rows, ignore_index=True)
    S["group"] = S["group"].fillna("전체(53개 역)")
    S["split"] = S["year"].map(YEARS)
    S.to_csv(P["res"] / "test2025_forecast_scores.csv", index=False, encoding="utf-8-sig")
    scores(day, ["year", "group", "station"]).to_csv(P["res"] / "test2025_forecast_by_station.csv", index=False,
                                                     encoding="utf-8-sig")
    day["month"] = pd.to_datetime(day["date"]).dt.month
    scores(day, ["year", "month"]).to_csv(P["res"] / "test2025_forecast_by_month.csv", index=False,
                                          encoding="utf-8-sig")
    scores(ev, ["year", "time_bin"]).to_csv(P["res"] / "test2025_forecast_by_timebin.csv", index=False,
                                            encoding="utf-8-sig")
    return S


# ============================================================== (2) 2025 placebo
def make_placebo_test(panel, cfg, meta, ev, rng, per_month):
    """tc.make_placebo와 같은 규칙으로 2025(test) 정상일 가짜 이벤트를 뽑는다."""
    stations, T = meta["stations"], meta["T"]
    S = len(stations)
    I, H = tc.input_size(cfg), tc.horizon(cfg)
    rec = cfg["main_recovery_days"] * NB
    nonw = ((panel["nonweather_mask"].values > 0) | (panel["zero_mask"].values > 0)).reshape(S, T)
    bad_out = (nonw | (panel["event_mask"].values > 0).reshape(S, T)
               | (panel["myeongjeol_pm2"].values > 0).reshape(S, T))
    csum = lambda b: np.concatenate([np.zeros((S, 1), dtype=np.int64), np.cumsum(b, axis=1)], axis=1)  # noqa: E731
    cs_in, cs_out = csum(nonw), csum(bad_out)
    lengths = ev.loc[ev["include_main"], "event_steps_used"].astype(int).values
    days = np.arange(T // NB)
    origins = days * NB
    dates = tc.BASE_DATE + pd.to_timedelta(days, unit="D")
    months = dates.month.values
    base = (dates >= pd.Timestamp(cfg["test_start"])) & (origins - I >= 0) & (origins + H <= T)
    cand_all, mon_all = origins[base], months[base]
    rows = []
    for i, s in enumerate(stations):
        L = rng.choice(lengths, size=len(cand_all))
        C = np.minimum(L + rec, H)
        ok = (cs_in[i, cand_all] - cs_in[i, cand_all - I]) == 0
        ok &= (cs_out[i, cand_all + C] - cs_out[i, cand_all]) == 0
        for mth in range(1, 13):
            idx = np.flatnonzero(ok & (mon_all == mth))
            if len(idx):
                for j in rng.choice(idx, size=min(per_month, len(idx)), replace=False):
                    rows.append(dict(station=s, origin_ds=int(cand_all[j]), split="test", month=mth,
                                     event_steps_used=int(L[j]), check_steps=int(C[j])))
    pl = pd.DataFrame(rows)
    pl["placebo_id"] = np.arange(1, len(pl) + 1)
    pl["end_ds"] = pl["origin_ds"] + pl["event_steps_used"] - 1
    pl["origin_date"] = (tc.BASE_DATE + pd.to_timedelta(pl["origin_ds"] // NB, unit="D")).dt.date.astype(str)
    return pl


def stage_placebo(P, cfg, scfg, panel, fits, workers):
    from scipy.stats import fisher_exact, mannwhitneyu
    meta = json.loads((P["cache"] / "meta.json").read_text(encoding="utf-8"))
    ev = pd.read_csv(P["res"] / "event_list_used.csv")
    rng = np.random.default_rng(2025)
    pl = make_placebo_test(panel, cfg, meta, ev, rng, cfg["placebo_per_station_month"]["validation"])
    pl["key"] = "Q" + pl["placebo_id"].astype(str)
    pl.to_csv(P["res"] / "test2025_placebo_list.csv", index=False, encoding="utf-8-sig")
    log(f"2025 placebo windows: {len(pl)}")
    pp = sc.predict_windows(pl[["key", "station", "origin_ds"]], panel, fits, cfg, scfg, workers)
    pp = tc.attach_actuals(pp, pl.rename(columns={"placebo_id": "wid"}), panel, meta, "placebo")
    pm = pd.DataFrame([dict(placebo_id=w, **tc.window_metrics(g, cfg, accuracy=True)) for w, g in pp.groupby("wid")])
    pm = pl.merge(pm, on="placebo_id").merge(ev.drop_duplicates("station")[["station", "group"]], on="station")
    pm.to_csv(P["res"] / "test2025_placebo_metrics.csv", index=False, encoding="utf-8-sig")

    # 정확도: 2025 placebo vs 2024 validation placebo (같은 계산)
    cols = ["wape_day1", "wape_all", "mape_all", "bias_all", "cover80", "cover95", "false_shock_rate",
            "false_surge_rate", "interval_width95"]
    pm["false_shock_rate"] = pm["shock_detected"].astype(float)
    pm["false_surge_rate"] = pm["surge_detected"].astype(float)
    acc25 = pm[[c for c in cols if c in pm]].mean().to_frame("test2025").T
    acc25.insert(0, "n", len(pm))
    acc = pd.read_csv(P["res"] / "placebo_accuracy.csv").set_index("split")
    acc = pd.concat([acc.loc[["validation"], ["n"] + [c for c in cols if c in acc]], acc25])
    acc.index.name = "split"
    acc.to_csv(P["res"] / "test2025_placebo_accuracy.csv", encoding="utf-8-sig")
    accm = pm.groupby("month")[["wape_all", "cover95", "false_shock_rate"]].mean()
    accm.to_csv(P["res"] / "test2025_placebo_by_month.csv", encoding="utf-8-sig")

    # placebo 검정: 2025 이벤트 vs 2025 정상일
    em = pd.read_csv(P["res"] / "event_metrics.csv")
    te = em[em["include_test"]]
    q05 = pm["cum_pct"].quantile(0.05)
    rows = []
    for lab, g in te.groupby("label"):
        a, n = int(g["shock_detected"].sum()), len(g)
        b, m = int(pm["shock_detected"].sum()), len(pm)
        rows.append(dict(label=lab, n_events=n, n_days=g["origin_date"].nunique(),
                         shock_rate=a / n, placebo_false_shock=b / m,
                         fisher_p=fisher_exact([[a, n - a], [b, m - b]], alternative="greater")[1],
                         cum_pct_mean=g["cum_pct"].mean(), placebo_cum_pct_mean=pm["cum_pct"].mean(),
                         mw_p=mannwhitneyu(g["cum_pct"], pm["cum_pct"], alternative="less").pvalue,
                         below_placebo_q05=float((g["cum_pct"] < q05).mean())))
    T_ = pd.DataFrame(rows)
    T_.to_csv(P["res"] / "test2025_placebo_test.csv", index=False, encoding="utf-8-sig")
    return acc, accm, T_


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=10)
    a = ap.parse_args()
    P = sc.paths(False)
    cfg = {**tc.DEFAULT_CFG, **json.loads((P["res"] / "run_config.json").read_text(encoding="utf-8"))["cfg"]}
    scfg = dict(sc.SARIMAX_CFG)
    panel = pd.read_parquet(P["cache"] / "panel.parquet")
    with open(P["cache"] / "fits.pkl", "rb") as f:
        fits = pickle.load(f)
    assert cfg["train_end"] == "2023-12-31"
    t0 = time.time()
    S = stage_year(P, panel, fits, scfg, a.workers)
    acc, accm, T_ = stage_placebo(P, cfg, scfg, panel, fits, a.workers)
    log(f"done in {(time.time() - t0) / 60:.1f} min")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        print(S.round(3).to_string(index=False))
        print(acc.round(3).to_string())
        print(accm.round(3).to_string())
        print(T_.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
