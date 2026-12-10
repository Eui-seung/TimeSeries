"""SARIMAX 2025 test 결과를 역 유형 가중치(요인점수)로 묶기

역마다 요인점수 3개(score_employment, score_residential, score_commercial_leisure;
data/processed/model_input_53stations.csv.gz)가 있다. 이 점수를 가중치로 써서 유형별 값을 낸다.
    - 음수 점수는 0으로 두고, 역마다 세 점수의 합이 1이 되도록 나눈다(역의 유형 구성비).
    - 유형 T의 값 = Σ_역 (구성비_T × 역의 지표) / Σ_역 구성비_T
    - 역의 지표: 역 하나에서 먼저 계산한 값(오차율, placebo 위양성률 등). 그래서 이용객이 많은 역이 더 크게 들어가지 않는다.
    - 비교용으로 기존 분류(group)의 단순 역 평균도 같이 낸다.

입력: scripts/sarimax_test2025_forecast.py 결과 (results/sarimax_cf/)
출력: results/sarimax_cf/test2025_typew_weights.csv, test2025_typew_forecast.csv,
      test2025_typew_placebo_accuracy.csv, test2025_typew_placebo_test.csv
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
R = ROOT / "results" / "sarimax_cf"
SCORES = {"Employment": "score_employment", "Residential": "score_residential",
          "Commercial & Leisure": "score_commercial_leisure"}
TYPES = list(SCORES)


def load_weights() -> pd.DataFrame:
    s = pd.read_csv(ROOT / "data" / "processed" / "model_input_53stations.csv.gz",
                    usecols=["station", "group", "type_kr"] + list(SCORES.values())).drop_duplicates("station")
    w = s[list(SCORES.values())].clip(lower=0)
    w = w.div(w.sum(axis=1), axis=0)
    w.columns = [f"w_{t}" for t in TYPES]
    out = pd.concat([s[["station", "group", "type_kr"]].reset_index(drop=True), w.reset_index(drop=True)], axis=1)
    out.to_csv(R / "test2025_typew_weights.csv", index=False, encoding="utf-8-sig")
    return out


def typew(st: pd.DataFrame, W: pd.DataFrame, keys: list[str], vals: list[str]) -> pd.DataFrame:
    """st: 역 단위 표(station + keys + vals). 유형 가중 평균과 기존 분류 단순 평균을 함께 돌려준다."""
    d = st.merge(W, on="station", how="left")
    rows = []
    for k, g in (d.groupby(keys) if keys else [((), d)]):
        base = dict(zip(keys, k if isinstance(k, tuple) else (k,)))
        for t in TYPES:
            w = g[f"w_{t}"]
            r = dict(base, 방식="요인점수 가중", 유형=t, 역수_실질=float(w.sum()))
            for v in vals:
                ok = g[v].notna()
                r[v] = float((g.loc[ok, v] * w[ok]).sum() / w[ok].sum()) if w[ok].sum() > 0 else np.nan
            rows.append(r)
        for t, gg in g.groupby("group"):
            rows.append(dict(base, 방식="기존 분류 단순평균", 유형=t, 역수_실질=float(len(gg)),
                             **{v: float(gg[v].mean()) for v in vals}))
        rows.append(dict(base, 방식="전체 역 단순평균", 유형="전체(53개 역)", 역수_실질=float(len(g)),
                         **{v: float(g[v].mean()) for v in vals}))
    return pd.DataFrame(rows)


def station_errors(pred: pd.DataFrame) -> pd.DataFrame:
    ev = pred[pred["eval"]].copy()
    rows = []
    for unit in ["시간대", "하루합"]:
        if unit == "하루합":
            d = ev.groupby(["year", "station", "date"]).agg(total=("total", "sum"), pred_once=("pred_once", "sum"),
                                                            pred_roll=("pred_roll", "sum"), nb=("total", "size"),
                                                            lo95=("lo95", "sum"), hi95=("hi95", "sum")).reset_index()
            d = d[d["nb"] == 19]
        else:
            d = ev
        for (y, s), g in d.groupby(["year", "station"]):
            r = dict(단위=unit, year=y, station=s)
            for m in ["once", "roll"]:
                e = (g["total"] - g[f"pred_{m}"]).abs()
                r[f"MAPE_{m}"] = float((e / g["total"]).mean() * 100)
                r[f"WAPE_{m}"] = float(e.sum() / g["total"].sum() * 100)
            if unit == "시간대":
                r["cover95_once"] = float(((g["total"] >= g["lo95"]) & (g["total"] <= g["hi95"])).mean() * 100)
            rows.append(r)
    return pd.DataFrame(rows)


def main():
    W = load_weights()
    # 1) 1년 한 번에 예측 오차율
    pred = pd.read_csv(R / "test2025_forecast_pred.csv.gz", parse_dates=["date"])
    se = station_errors(pred)
    # 안국 2025-04-03~04(탄핵 선고, 역 무정차·폐쇄로 이용객 극소): 날씨와 무관한 사건이라 뺀 값도 낸다
    drop = (pred["station"] == "안국") & pred["date"].isin(pd.to_datetime(["2025-04-03", "2025-04-04"]))
    se2 = station_errors(pred[~drop])
    se2["안국 4/3~4 제외"] = True
    se["안국 4/3~4 제외"] = False
    F = typew(pd.concat([se, se2]), W, ["단위", "안국 4/3~4 제외", "year"],
              ["MAPE_once", "WAPE_once", "MAPE_roll", "WAPE_roll", "cover95_once"])
    F["split"] = F["year"].map({2024: "validation", 2025: "test"})
    F.to_csv(R / "test2025_typew_forecast.csv", index=False, encoding="utf-8-sig")

    # 2) placebo 정확도: 2024 validation vs 2025 test (역 단위 먼저)
    p24 = pd.read_csv(R / "placebo_metrics.csv")
    p24 = p24[p24["split"] == "validation"]
    p25 = pd.read_csv(R / "test2025_placebo_metrics.csv")
    rows = []
    for split, p in [("validation", p24), ("test2025", p25)]:
        g = p.groupby("station").agg(wape_all=("wape_all", "mean"), cover95=("cover95", "mean"),
                                     false_shock=("shock_detected", "mean"), cum_pct=("cum_pct", "mean"),
                                     n=("placebo_id", "size")).reset_index()
        g["split"] = split
        rows.append(g)
    PA = typew(pd.concat(rows), W, ["split"], ["wape_all", "cover95", "false_shock", "cum_pct"])
    PA.to_csv(R / "test2025_typew_placebo_accuracy.csv", index=False, encoding="utf-8-sig")

    # 3) placebo 검정: 2025 이벤트 vs 2025 정상일 (역 단위로 먼저 계산 후 유형 가중)
    em = pd.read_csv(R / "event_metrics.csv")
    te = em[em["include_test"]]
    q05 = p25.groupby("station")["cum_pct"].quantile(0.05).rename("q05")
    pst = p25.groupby("station").agg(placebo_false_shock=("shock_detected", "mean"),
                                     placebo_cum_pct=("cum_pct", "mean")).join(q05).reset_index()
    t = te.merge(pst, on="station", how="left")
    t["below_q05"] = t["cum_pct"] < t["q05"]
    st = t.groupby(["label", "station"]).agg(shock_rate=("shock_detected", "mean"), cum_pct=("cum_pct", "mean"),
                                             below_q05=("below_q05", "mean"),
                                             placebo_false_shock=("placebo_false_shock", "first"),
                                             placebo_cum_pct=("placebo_cum_pct", "first"),
                                             n_events=("event_id", "size")).reset_index()
    PT = typew(st, W, ["label"], ["shock_rate", "placebo_false_shock", "cum_pct", "placebo_cum_pct", "below_q05"])
    PT["shock_minus_placebo"] = PT["shock_rate"] - PT["placebo_false_shock"]
    PT.to_csv(R / "test2025_typew_placebo_test.csv", index=False, encoding="utf-8-sig")

    with pd.option_context("display.width", 250, "display.max_columns", 30, "display.max_rows", 500):
        print(W.round(2).head(3).to_string(index=False))
        print(F.round(2).to_string(index=False))
        print(PA.round(3).to_string(index=False))
        print(PT.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
