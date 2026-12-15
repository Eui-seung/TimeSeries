"""TiDE 결과로 역 특성(고용·주거·상업·여가 점수, 역 유형)에 따른 충격 차이 분석

tide_counterfactual.py의 evaluate가 만든 결과만 읽는다 (모델·GPU 필요 없음).

하는 일
    1) 역 특성 회귀: 역별 충격 비율·누적 차이(cum_pct)를 요인 점수로 회귀 (가중 최소제곱, 가중치 = 역의 이벤트 수, HC3)
       모형 3개를 나란히 낸다
         scores     점수 3개만 (04c 노트북과 같은 형태)
         +width     + 역의 평균 예측구간 폭: 업무지구 역은 구간이 넓어 '충격' 판정이 덜 나오는 문제 통제
         +log_ride  + 역의 하루 평균 승객(로그): 업무·상업 점수가 높은 역은 큰 역이라 '역 규모' 효과와 섞이는 문제 통제
       충격 비율은 구간 폭에 영향을 받으므로, 효과 '크기'는 cum_pct 쪽을 더 믿는다.
    2) 시간대별 역 유형 비교: 이벤트 구간의 (실제-기준선)/기준선을 역 유형 x 시간대(출근·낮·퇴근 등) x 평일/주말로
       합계 비율로 내고, 같은 날 시작한 이벤트를 묶은 cluster bootstrap 95% CI를 붙인다.
       '출퇴근은 날씨가 나빠도 해야 하는 이동'이라면 업무지구 역은 출퇴근 시간에 덜 줄고 낮·저녁에 더 줄어야 한다.

입력
    results/tide/event_metrics.csv, results/tide/tide_event_predictions.csv.gz  (tide_counterfactual.py evaluate·predict 결과)
    results/station_scores_53.csv  (04c 노트북의 역별 요인 점수)
    model_input_53_hourly.csv (저장소 루트) 또는 data/processed/model_input_53_hourly.csv.gz  (평균 승객, 공휴일)
출력
    results/tide/station_regression.csv, station_effects.csv, timeofday_by_group.csv, station_analysis_summary.txt
    figures/tide/fig11_station_regression.png, fig12_timeofday_by_group.png

실행 (저장소 루트에서)
    python scripts/tide_station_analysis.py
    python scripts/tide_station_analysis.py --res tide --fig tide   # 결과가 다른 폴더에 있을 때
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import tide_counterfactual as tc  # noqa: E402  (그림 스타일·색, 시간대 이름을 같이 쓴다)

SCORES = ["고용 점수", "주거 점수", "상업·여가 점수"]
KINDS = ["폭염", "한파", "호우"]  # 주의보급·경보급을 합친다 (04c와 같은 단위)
MODELS = {"scores": [], "+width": ["width"], "+log_ride": ["log_ride"]}
MODEL_KR = {"scores": "점수만", "+width": "+예측구간 폭", "+log_ride": "+평균 승객(로그)"}
OUTCOME_KR = {"shock": "충격 비율", "cum": "누적 차이(cum_pct)"}

# 시간대 묶음 (구간 끝 시각 기준 이름: h07_08 = 07~08시)
PERIODS = {
    "새벽(~07시)": ["before_06", "h06_07"],
    "출근(07~09시)": ["h07_08", "h08_09"],
    "낮(09~18시)": [f"h{h:02d}_{h + 1:02d}" for h in range(9, 18)],
    "퇴근(18~20시)": ["h18_19", "h19_20"],
    "저녁(20~24시)": [f"h{h:02d}_{h + 1:02d}" for h in range(20, 24)],
}
PERIOD_OF = {b: p for p, bins in PERIODS.items() for b in bins}
GROUP_KR = {"Employment": "업무", "Commercial & Leisure": "상업·여가", "Mixed": "혼합", "Residential": "주거"}


def log(msg):
    tc.log(msg)


def load_inputs(res: Path):
    em = pd.read_csv(res / "event_metrics.csv")
    em = em[em["include_main"].astype(bool)].copy()
    em["kind"] = em["label"].str.split().str[0]
    sc = pd.read_csv(ROOT / "results" / "station_scores_53.csv").rename(columns={"역": "station"})
    src = ROOT / "model_input_53_hourly.csv"
    if not src.exists():
        src = ROOT / "data" / "processed" / "model_input_53_hourly.csv.gz"
    log(f"read {src.name} (평균 승객, 공휴일)")
    mi = pd.read_csv(src, usecols=["station", "date", "total", "holiday"])
    ride = mi.groupby(["station", "date"])["total"].sum().groupby("station").mean().rename("ride")
    hol = mi.groupby("date")["holiday"].max()
    hol.index = pd.to_datetime(hol.index)
    return em, sc, ride, hol


# ============================================================== 1) 역 특성 회귀
def station_table(em, sc, ride) -> pd.DataFrame:
    st = em.groupby(["kind", "station"]).agg(
        n=("event_id", "size"), shock=("shock_detected", "mean"), cum=("cum_pct", "mean"),
        width=("interval_width95", "mean"), group=("group", "first")).reset_index()
    st = st.merge(sc, on="station", how="inner").merge(ride.reset_index(), on="station", how="left")
    st["log_ride"] = np.log(st["ride"])
    return st


def station_regression(st) -> pd.DataFrame:
    import statsmodels.api as sm
    rows = []
    for kind in KINDS:
        g = st[st["kind"] == kind].dropna(subset=SCORES + ["width", "log_ride"])
        if len(g) < len(SCORES) + 3:
            continue
        for y in ["shock", "cum"]:
            for mname, extra in MODELS.items():
                X = SCORES + extra
                fit = sm.WLS(g[y], sm.add_constant(g[X]), weights=g["n"]).fit(cov_type="HC3")
                ci = fit.conf_int()
                for v in X:
                    rows.append(dict(kind=kind, outcome=y, model=mname, variable=v, coef=fit.params[v],
                                     se=fit.bse[v], p=fit.pvalues[v], ci_lo=ci.loc[v, 0], ci_hi=ci.loc[v, 1],
                                     r2=fit.rsquared, n_stations=len(g), n_events=int(g["n"].sum())))
    return pd.DataFrame(rows)


# ============================================================== 2) 시간대별 역 유형 비교
def cluster_boot_ratio(d: pd.DataFrame, n_iter: int, rng) -> tuple[float, float]:
    """Σgap/Σyhat 의 95% CI. 같은 날 시작한 이벤트(origin_date)를 한 묶음으로 리샘플링."""
    agg = d.groupby("origin_date")[["gap", "yhat"]].sum().values
    k = len(agg)
    if k < 2:
        return np.nan, np.nan
    idx = rng.integers(0, k, (n_iter, k))
    s = agg[idx].sum(axis=1)
    r = s[:, 0] / s[:, 1]
    return float(np.percentile(r, 2.5)), float(np.percentile(r, 97.5))


def timeofday_by_group(res: Path, em, hol, n_iter: int, rng) -> pd.DataFrame:
    pr = pd.read_csv(res / "tide_event_predictions.csv.gz",
                     usecols=["event_id", "date", "time_bin", "phase", "y", "yhat"])
    pr = pr[pr["phase"] == "event"].merge(em[["event_id", "kind", "group", "origin_date"]], on="event_id")
    pr["date"] = pd.to_datetime(pr["date"])
    off = (pr["date"].dt.dayofweek >= 5) | pr["date"].map(hol).fillna(0).astype(bool)
    pr["daytype"] = np.where(off, "주말·공휴일", "평일")
    pr["period"] = pr["time_bin"].map(PERIOD_OF)
    pr["gap"] = pr["y"] - pr["yhat"]
    rows = []
    for (kind, grp, dt, per), d in pr.groupby(["kind", "group", "daytype", "period"]):
        lo, hi = cluster_boot_ratio(d, n_iter, rng)
        rows.append(dict(kind=kind, group=grp, daytype=dt, period=per, n_events=d["event_id"].nunique(),
                         n_days=d["origin_date"].nunique(), pct=d["gap"].sum() / d["yhat"].sum(),
                         ci_lo=lo, ci_hi=hi))
    out = pd.DataFrame(rows)
    out["period"] = pd.Categorical(out["period"], list(PERIODS), ordered=True)
    return out.sort_values(["kind", "daytype", "group", "period"]).reset_index(drop=True)


# ============================================================== 요약·그림
def write_summary(res, reg, tod, st):
    pd.set_option("display.width", 220)
    L = ["TiDE 결과: 역 특성에 따른 충격 차이", ""]
    L.append("1. 역 특성 회귀 (역 53개, 가중 최소제곱, 가중치 = 역의 이벤트 수, HC3 표준오차)")
    L.append("   계수 = 점수 1 증가당 변화. shock: 충격 판정 비율(0~1), cum: 누적 차이 (음수 = 감소, 0.01 = 1%p)")
    t = reg[reg["variable"].isin(SCORES)].copy()
    t["cell"] = t.apply(lambda r: f"{r['coef']:+.4f} (p={r['p']:.3f})", axis=1)
    piv = t.pivot_table(index=["kind", "outcome", "variable"], columns="model", values="cell", aggfunc="first")
    L.append(piv[list(MODELS)].to_string())
    L.append("")
    cor = st.drop_duplicates("station")[SCORES + ["width", "log_ride"]].corr().loc[["width", "log_ride"], SCORES]
    L.append("   점수와 통제 변수의 상관 (역 단위)")
    L.append(cor.round(2).to_string())
    L.append("")
    L.append("2. 시간대별 역 유형 비교 (평일, 이벤트 구간 Σ(실제-기준선)/Σ기준선, %)")
    w = tod[tod["daytype"] == "평일"].copy()
    w["cell"] = w.apply(lambda r: f"{r['pct'] * 100:+.1f} [{r['ci_lo'] * 100:+.1f},{r['ci_hi'] * 100:+.1f}]", axis=1)
    for kind in KINDS:
        k = w[w["kind"] == kind]
        if k.empty:
            continue
        L.append(f"  [{kind}]")
        L.append(k.pivot_table(index="group", columns="period", values="cell", aggfunc="first", observed=True)
                 .rename(index=GROUP_KR).to_string())
    L.append("")
    L.append("읽는 법")
    L.append("- 충격 비율은 예측구간 폭에 영향을 받는다 (업무지구 역은 구간이 넓어 '충격' 판정이 덜 나옴).")
    L.append("  +width 모형에서도 남는 효과, 그리고 구간과 상관없는 cum(누적 차이) 쪽 효과를 더 믿는다.")
    L.append("- 점수는 역 규모(평균 승객)와 상관이 높다. +log_ride에서 사라지는 효과는 '역 유형' 효과인지 '큰 역' 효과인지 구분할 수 없다.")
    L.append("- 시간대 표: 업무지구 역이 출근·퇴근 시간에 덜 줄고 낮·저녁에 더 줄면 '출퇴근은 필수 이동'이라는 해석과 맞는다.")
    L.append("  [ ]는 같은 날 시작한 이벤트를 묶은 cluster bootstrap 95% CI. 이벤트 날짜 수가 적은 칸은 CI가 넓다.")
    (res / "station_analysis_summary.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


def plot(reg, tod, fig_dir: Path):
    plt = tc.setup_mpl()
    PAL = tc.PAL
    mcol = {"scores": PAL["blue"], "+width": PAL["orange"], "+log_ride": PAL["violet"]}

    # fig11 계수 그림: 행 = 결과(충격 비율, cum), 열 = 특보 종류, 점수별로 모형 3개
    kinds = [k for k in KINDS if k in set(reg["kind"])]
    fig, axes = plt.subplots(2, len(kinds), figsize=(4.4 * len(kinds), 7), sharey=True)
    axes = np.atleast_2d(axes)
    for i, y in enumerate(["shock", "cum"]):
        for j, kind in enumerate(kinds):
            ax = axes[i, j]
            d = reg[(reg["kind"] == kind) & (reg["outcome"] == y) & reg["variable"].isin(SCORES)]
            scale = 100  # %p 로 보여준다
            for k, (mname, col) in enumerate(mcol.items()):
                dm = d[d["model"] == mname].set_index("variable").reindex(SCORES)
                yy = np.arange(len(SCORES)) + (k - 1) * 0.22
                ax.errorbar(dm["coef"] * scale, yy,
                            xerr=[(dm["coef"] - dm["ci_lo"]) * scale, (dm["ci_hi"] - dm["coef"]) * scale],
                            fmt="o", color=col, ms=5, capsize=2, lw=1.2, label=MODEL_KR[mname])
            ax.axvline(0, color=PAL["text2"], lw=0.8)
            ax.set_yticks(range(len(SCORES)), SCORES)
            ax.invert_yaxis()
            ax.set_title(f"{kind} | {OUTCOME_KR[y]}", fontsize=10, loc="left")
            ax.set_xlabel("점수 1 증가당 변화 (%p)")
    h, l = axes[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, fontsize=9)
    fig.suptitle("역 특성 회귀 (점: 계수, 선: 95% CI). 통제 변수를 넣어도 0을 벗어나면 그 점수 효과를 믿을 수 있다", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(fig_dir / "fig11_station_regression.png"); plt.close(fig)

    # fig12 시간대별: 행 = 특보 종류, 열 = 평일/주말, 선 = 역 유형
    gcol = {"Employment": PAL["blue"], "Commercial & Leisure": PAL["magenta"], "Mixed": PAL["yellow"],
            "Residential": PAL["green"]}
    kinds = [k for k in KINDS if k in set(tod["kind"])]
    dts = ["평일", "주말·공휴일"]
    fig, axes = plt.subplots(len(kinds), 2, figsize=(12, 3.3 * len(kinds)), sharex=True)
    axes = np.atleast_2d(axes)
    x = np.arange(len(PERIODS))
    for i, kind in enumerate(kinds):
        for j, dt in enumerate(dts):
            ax = axes[i, j]
            for k, (grp, col) in enumerate(gcol.items()):
                d = tod[(tod["kind"] == kind) & (tod["daytype"] == dt) & (tod["group"] == grp)]
                d = d.set_index("period").reindex(list(PERIODS))
                xx = x + (k - 1.5) * 0.12
                ax.errorbar(xx, d["pct"] * 100, yerr=[(d["pct"] - d["ci_lo"]) * 100, (d["ci_hi"] - d["pct"]) * 100],
                            fmt="-o", color=col, ms=4, capsize=2, lw=1.4, label=GROUP_KR[grp])
            ax.axhline(0, color=PAL["text2"], lw=0.8)
            ax.set_title(f"{kind} | {dt}", fontsize=10, loc="left")
            ax.set_ylabel("(실제-기준선)/기준선, %")
            ax.set_xticks(x, list(PERIODS), fontsize=8)
    axes[0, 0].legend(fontsize=8, ncol=4)
    fig.suptitle("이벤트 구간 시간대별 이용객 차이 (역 유형별, 선: 95% CI)", fontsize=11)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig12_timeofday_by_group.png"); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--res", default="results/tide", help="evaluate 결과 폴더 (저장소 루트 기준)")
    ap.add_argument("--fig", default="figures/tide", help="그림 저장 폴더")
    ap.add_argument("--bootstrap-iter", type=int, default=1000)
    a = ap.parse_args()
    res, fig_dir = ROOT / a.res, ROOT / a.fig
    fig_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(11)

    em, sc, ride, hol = load_inputs(res)
    st = station_table(em, sc, ride)
    st.to_csv(res / "station_effects.csv", index=False, encoding="utf-8-sig")
    log("station regression")
    reg = station_regression(st)
    reg.to_csv(res / "station_regression.csv", index=False, encoding="utf-8-sig")
    log("time of day by group")
    tod = timeofday_by_group(res, em, hol, a.bootstrap_iter, rng)
    tod.to_csv(res / "timeofday_by_group.csv", index=False, encoding="utf-8-sig")
    write_summary(res, reg, tod, st)
    plot(reg, tod, fig_dir)
    log(f"saved: {res} / {fig_dir}")


if __name__ == "__main__":
    main()
