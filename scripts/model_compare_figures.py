"""SARIMAX · TiDE · LightGBM 반사실 기준선 비교 그림 (영어, 발표용). 모델 실행 없이 결과 CSV만 읽는다.

  python scripts/model_compare_figures.py

세 모델 결과는 서로 다른 브랜치에 있어 `git show`로 직접 읽는다 (브랜치를 합치지 않아도 됨).
  SARIMAX  : origin/main                 results/sarimax_cf/
  TiDE     : 작업 폴더                    results/tide/
  LightGBM : origin/lgbm-counterfactual  results/lgbm/

출력 (figures/model_compare/)
  fig01_baseline_quality_en.png       평범한 날(플라시보) 기준선 품질 표: 오차·치우침·구간 적중률·구간 폭·오판
  fig02_effect_forest_en.png          특보 유형별 평균 누적 변화와 95% CI (세 모델 나란히)
  fig03_interval_calibration_en.png   예측구간 보정: 80%·95% 적중률, 95% 구간 폭, 평범한 날 오판 비율
  fig04_effect_simple_en.png          fig02 요약판 (발표 본문용): 유형 4개 x 모델 3개, 호우 경보 제외
  model_compare_numbers.csv           그림에 쓴 숫자 (검토용)
"""
from __future__ import annotations

import io
import subprocess
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures" / "model_compare"

SOURCES = {  # 모델: (git ref 또는 None=작업 폴더, 결과 폴더)
    "SARIMAX": ("origin/main", "results/sarimax_cf"),
    "TiDE": (None, "results/tide"),
    "LightGBM": ("origin/lgbm-counterfactual", "results/lgbm"),
}
MODELS = list(SOURCES)
# 브랜치에 아직 없는 결과 파일: 작업 폴더 루트에 받은 LightGBM 2025 플라시보 (train·2024 행이 results/lgbm과 동일함을 확인)
LOCAL_EXTRA = {("LightGBM", "placebo_accuracy_test2025.csv"): ROOT / "placebo_accuracy_test2025.csv"}
COLOR = {"SARIMAX": "#257de0", "TiDE": "#f47230", "LightGBM": "#00b894"}
MARKER = {"SARIMAX": "o", "TiDE": "s", "LightGBM": "D"}

TEXT, TEXT2, TEXT3, LINE, BAND = "#191919", "#666666", "#8c8c8c", "#d9d9d9", "#f5f5f5"
BEST_BG = "#eef4fc"

LABELS = ["한파 주의보급", "호우 주의보급", "호우 경보급", "폭염 경보급", "폭염 주의보급"]
LABEL_EN = {"폭염 주의보급": "Heatwave advisory", "폭염 경보급": "Heatwave warning",
            "한파 주의보급": "Cold wave advisory", "호우 주의보급": "Heavy rain advisory",
            "호우 경보급": "Heavy rain warning"}
SPLITS = [("train", "Train", "through 2023"), ("validation", "2024", "validation"), ("test", "2025", "test")]

# LightGBM 이상치: |cum_pct| > 50%인 이벤트 = 2022-09-05 강남권 9개 역 호우 주의보
# (lag 21일 전 = 광복절, 28일 전 = 가린 날이라 기준선 붕괴). 같은 날 나머지 역은 정상이라 남긴다.
OUTLIER = dict(label="호우 주의보급", abs_cum_pct=0.5)
BOOT_ITER, SEED = 1000, 0

plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "savefig.dpi": 200, "savefig.bbox": "tight",
                     "axes.edgecolor": LINE, "axes.labelcolor": TEXT2, "xtick.color": TEXT2,
                     "ytick.color": TEXT2, "text.color": TEXT})


# ---------------------------------------------------------------- 읽기
def read_csv(model: str, name: str) -> pd.DataFrame | None:
    ref, folder = SOURCES[model]
    extra = LOCAL_EXTRA.get((model, name))
    if extra is not None and extra.exists():
        return pd.read_csv(extra, encoding="utf-8-sig")
    if ref is None:
        p = ROOT / folder / name
        return pd.read_csv(p, encoding="utf-8-sig") if p.exists() else None
    r = subprocess.run(["git", "--no-pager", "show", f"{ref}:{folder}/{name}"], cwd=ROOT,
                       capture_output=True, timeout=120)
    if r.returncode != 0:
        return None
    return pd.read_csv(io.BytesIO(r.stdout), encoding="utf-8-sig")


def placebo_table() -> pd.DataFrame:
    """모델 x 기간 플라시보 정확도. 2025는 모델마다 파일 이름이 다르다."""
    rows = []
    for m in MODELS:
        acc = read_csv(m, "placebo_accuracy.csv")
        t25 = read_csv(m, "placebo_accuracy_test2025.csv")
        if t25 is None:
            t25 = read_csv(m, "test2025_placebo_accuracy.csv")
        for key, _, _ in SPLITS:
            if key == "test":
                src = t25[t25["split"].isin(["test", "test2025"])] if t25 is not None else pd.DataFrame()
            else:
                src = acc[acc["split"] == key]
            if src.empty:
                rows.append(dict(model=m, split=key))
            else:
                rows.append(dict(model=m, split=key, **src.iloc[0].drop("split").to_dict()))
    return pd.DataFrame(rows)


def cluster_boot(v: pd.DataFrame, rng) -> tuple[float, float]:
    """같은 날 시작한 이벤트를 한 묶음으로 리샘플링 (tide_counterfactual.cluster_boot와 같은 방식)."""
    groups = [g["cum_pct"].values for _, g in v.dropna(subset=["cum_pct"]).groupby("origin_date")]
    k = len(groups)
    stats = [np.concatenate([groups[i] for i in rng.integers(0, k, k)]).mean() for _ in range(BOOT_ITER)]
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def effect_table() -> pd.DataFrame:
    rows = []
    for m in MODELS:
        s = read_csv(m, "event_summary_by_type.csv").set_index("label")
        for lab in LABELS:
            r = s.loc[lab]
            rows.append(dict(model=m, label=lab, variant="all", n=int(r["n_station_events"]),
                             days=int(r["n_unique_origin_days"]), mean=r["cum_pct_mean"],
                             lo=r["cum_pct_ci_lo"], hi=r["cum_pct_ci_hi"]))
    # LightGBM 이상치 제외 값 (CI는 같은 cluster bootstrap으로 다시 계산)
    ev = read_csv("LightGBM", "event_metrics.csv")
    ev = ev[ev["include_main"].astype(bool) & (ev["label"] == OUTLIER["label"])].copy()
    ev["origin_date"] = ev["origin_date"].astype(str).str[:10]
    out = ev["cum_pct"].abs() > OUTLIER["abs_cum_pct"]
    assert set(ev.loc[out, "origin_date"]) == {"2022-09-05"}, ev.loc[out, ["station", "origin_date"]]
    keep = ev[~out]
    lo, hi = cluster_boot(keep, np.random.default_rng(SEED))
    rows.append(dict(model="LightGBM", label=OUTLIER["label"], variant="excl_outlier", n=len(keep),
                     days=keep["origin_date"].nunique(), mean=keep["cum_pct"].mean(), lo=lo, hi=hi,
                     n_removed=int(out.sum())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 공통 도구
def fmt_pct(v, digits=1, sign=False):
    if pd.isna(v):
        return "–"
    s = f"{v * 100:+.{digits}f}" if sign else f"{v * 100:.{digits}f}"
    return s.replace("-", "−")


def legend_handles(markersize=8):
    return [Line2D([], [], marker=MARKER[m], color=COLOR[m], lw=0, markersize=markersize,
                   markeredgecolor="white", markeredgewidth=1, label=m) for m in MODELS]


def title_block(fig, title, subtitle, y=0.995):
    fig.text(0.0, y, title, fontsize=16, fontweight="bold", ha="left", va="top")
    fig.text(0.0, y - 0.055, subtitle, fontsize=10.5, color=TEXT2, ha="left", va="top")


# ---------------------------------------------------------------- fig01 표
def fig01(pl: pd.DataFrame):
    cols = [  # key, header, formatter, "best" 기준 (None = 강조 안 함)
        ("wape_day1", "WAPE\nday 1 (%)", lambda v: fmt_pct(v, 2), lambda s: s),
        ("bias_all", "Bias\n(%)", lambda v: fmt_pct(v, 2, sign=True), lambda s: s.abs()),
        ("cover80", "80% PI\ncoverage (%)", lambda v: fmt_pct(v, 1), lambda s: (s - 0.80).abs()),
        ("cover95", "95% PI\ncoverage (%)", lambda v: fmt_pct(v, 1), lambda s: (s - 0.95).abs()),
        ("interval_width95", "95% PI\nwidth", lambda v: "–" if pd.isna(v) else f"{v:.2f}", None),
        ("false_shock_rate", "False shock\nrate (%)", lambda v: fmt_pct(v, 1), lambda s: s),
    ]
    targets = {"cover80": "target 80", "cover95": "target 95", "wape_day1": "lower is better",
               "bias_all": "closer to 0", "false_shock_rate": "lower is better", "interval_width95": "÷ forecast"}

    x_model, x_cols = 0.0, 0.30
    w_col = (1 - x_cols) / len(cols)
    row_h, head_h, grp_h = 0.052, 0.10, 0.058
    n_rows = len(SPLITS) * (len(MODELS) + 1)
    total_h = head_h + n_rows * row_h + len(SPLITS) * (grp_h - row_h)

    fig = plt.figure(figsize=(12.5, 7.3))
    ax = fig.add_axes([0, 0, 1, 0.915])
    ax.set_xlim(0, 1)
    ax.set_ylim(-total_h - 0.01, 0.005)
    ax.axis("off")
    title_block(fig, "Baseline quality on normal days",
                "Same placebo windows (no alert) for all three models. Best value in each period is shaded.")

    # 헤더
    y = 0
    ax.text(x_model + 0.01, y - head_h / 2, "Period / model", fontsize=10.5, color=TEXT2, va="center")
    for j, (key, head, _, _) in enumerate(cols):
        cx = x_cols + w_col * (j + 0.5)
        ax.text(cx, y - head_h * 0.42, head, fontsize=10.5, fontweight="bold", ha="center", va="center",
                linespacing=1.1)
        ax.text(cx, y - head_h * 0.90, targets[key], fontsize=8.5, color=TEXT3, ha="center", va="center")
    y -= head_h + 0.008
    ax.plot([0, 1], [y, y], color=TEXT, lw=1.2)

    for key, name, sub in SPLITS:
        g = pl[pl["split"] == key].set_index("model")
        n = g["n"].dropna()
        n_txt = f"n = {int(n.iloc[0]):,} windows" if len(n) else ""
        ax.text(x_model + 0.01, y - grp_h / 2 - 0.004, name, fontsize=12, fontweight="bold", va="center")
        ax.text(x_model + 0.075, y - grp_h / 2 - 0.004, f"{sub} · {n_txt}", fontsize=9.5, color=TEXT2,
                va="center")
        y -= grp_h
        best = {}  # 표시 자릿수로 반올림해 같으면 공동 1위로 모두 칠한다
        for key_c, _, f, crit in cols:
            if crit is None or key_c not in g:
                continue
            v = g[key_c].dropna()
            if len(v) < 2:
                continue
            shown = v.map(lambda x: float(f(x).replace("−", "-").replace("+", "")) / 100)
            c = crit(shown).round(6)
            best[key_c] = set(c[c == c.min()].index)
        for m in MODELS:
            r = g.loc[m] if m in g.index else pd.Series(dtype=float)
            missing = r.get("wape_day1") is None or pd.isna(r.get("wape_day1"))
            cy = y - row_h / 2
            ax.plot([x_model + 0.025], [cy], marker=MARKER[m], color=COLOR[m], markersize=8,
                    markeredgecolor="white", markeredgewidth=1)
            ax.text(x_model + 0.045, cy, m, fontsize=11, va="center")
            if missing:
                ax.text(x_cols + (1 - x_cols) / 2, cy, "not evaluated (no 2025 placebo run)", fontsize=10,
                        color=TEXT3, style="italic", ha="center", va="center")
            else:
                for j, (key_c, _, f, _) in enumerate(cols):
                    cx = x_cols + w_col * j
                    is_best = m in best.get(key_c, set())
                    if is_best:
                        ax.add_patch(plt.Rectangle((cx + 0.006, y - row_h + 0.006), w_col - 0.012, row_h - 0.012,
                                                   facecolor=BEST_BG, edgecolor="none"))
                    ax.text(cx + w_col / 2, cy, f(r[key_c]), fontsize=11, ha="center", va="center",
                            fontweight="bold" if is_best else "normal")
            y -= row_h
        ax.plot([0, 1], [y, y], color=LINE, lw=0.8)

    fig.text(0.0, -0.01,
             "WAPE day 1 = Σ|actual − baseline| / Σ actual on the first day of the window.  "
             "Bias = (actual − baseline) / baseline; positive = baseline too low.\n"
             "PI coverage = share of hourly bins inside the prediction interval.  "
             "95% PI width = interval width ÷ forecast.  "
             "False shock = normal window flagged as a shock (2 consecutive bins below the 95% PI).\n"
             "2024 was used for early stopping by TiDE and LightGBM, so 2025 is the only fully unseen year. "
             "Width is not ranked: narrower is better only if coverage holds.",
             fontsize=8.8, color=TEXT2, ha="left", va="top", linespacing=1.5)
    out = FIG / "fig01_baseline_quality_en.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


# ---------------------------------------------------------------- fig02 포레스트
def fig02(ef: pd.DataFrame):
    rows = []  # (label, model, variant)
    for lab in LABELS:
        for m in MODELS:
            rows.append((lab, m, "all"))
        if lab == OUTLIER["label"]:
            rows.append((lab, "LightGBM", "excl_outlier"))
    # y 좌표: 유형 사이 간격
    ys, y, prev = [], 0.0, None
    for lab, _, _ in rows:
        if prev is not None and lab != prev:
            y += 0.9
        ys.append(y)
        y += 1
        prev = lab
    ys = np.array(ys)

    fig, ax = plt.subplots(figsize=(12.5, 8.4))
    fig.subplots_adjust(left=0.29, right=0.80, top=0.86, bottom=0.13)
    title_block(fig, "Weather-alert effect on ridership: three baselines agree",
                "Mean cumulative change vs. counterfactual baseline (actual − baseline) / baseline, "
                "with 95% cluster-bootstrap CI. Train + 2024 events (2,336 station-events).", y=0.985)

    # 유형 띠
    for i, lab in enumerate(LABELS):
        yy = ys[[r[0] == lab for r in rows]]
        if i % 2 == 0:
            ax.axhspan(yy.min() - 0.6, yy.max() + 0.6, color=BAND, zorder=0, lw=0)
        e = ef[(ef["label"] == lab) & (ef["variant"] == "all")].iloc[0]
        ax.text(-0.55, yy.mean() - 0.18, LABEL_EN[lab], transform=ax.get_yaxis_transform(), fontsize=12,
                fontweight="bold", ha="left", va="center")
        ax.text(-0.55, yy.mean() + 0.42, f"n = {e['n']:,} · {e['days']} alert days", fontsize=9.5,
                color=TEXT2, transform=ax.get_yaxis_transform(), ha="left", va="center")

    ax.axvline(0, color=TEXT2, lw=1, zorder=1)
    for (lab, m, var), yy in zip(rows, ys):
        e = ef[(ef["label"] == lab) & (ef["model"] == m) & (ef["variant"] == var)].iloc[0]
        mean, lo, hi = e["mean"] * 100, e["lo"] * 100, e["hi"] * 100
        hollow = var == "excl_outlier"
        ax.plot([lo, hi], [yy, yy], color=COLOR[m], lw=2, solid_capstyle="round", zorder=2,
                ls=(0, (3, 2)) if hollow else "-")
        ax.plot([mean], [yy], marker=MARKER[m], markersize=9, zorder=3,
                color="white" if hollow else COLOR[m], markeredgecolor=COLOR[m] if hollow else "white",
                markeredgewidth=1.8 if hollow else 1.2)
        name = f"{m} excl. outliers" if hollow else m
        ax.text(-0.015, yy, name, transform=ax.get_yaxis_transform(), fontsize=10,
                color=TEXT2 if hollow else TEXT, ha="right", va="center", style="italic" if hollow else "normal")
        ax.text(1.02, yy, f"{fmt_pct(e['mean'], 1, True)}   [{fmt_pct(e['lo'], 1, True)}, {fmt_pct(e['hi'], 1, True)}]",
                transform=ax.get_yaxis_transform(), fontsize=10, color=TEXT2 if hollow else TEXT,
                ha="left", va="center", family=["Consolas", "DejaVu Sans Mono"])

    ax.text(1.02, ys.min() - 1.0, "Mean   [95% CI], %", transform=ax.get_yaxis_transform(), fontsize=9.5,
            color=TEXT2, ha="left", va="center", fontweight="bold")
    ax.set_ylim(ys.max() + 0.8, ys.min() - 0.8)
    ax.set_yticks([])
    ax.set_xlim(-11, 9)
    ax.set_xticks(range(-10, 10, 2))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%".replace("-", "−") if v else "0")
    ax.grid(axis="x", color=LINE, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="x", length=0, labelsize=10)
    ax.set_xlabel("← fewer riders than expected          Cumulative change (%)          more riders →",
                  fontsize=10, color=TEXT2, labelpad=8)
    ax.legend(handles=legend_handles(), loc="lower left", bbox_to_anchor=(-0.55, 1.0), ncol=3, frameon=False,
              fontsize=10.5, handletextpad=0.3, columnspacing=1.4)

    ex = ef[ef["variant"] == "excl_outlier"].iloc[0]
    fig.text(0.0, 0.035,
             f"Dashed LightGBM row: heavy-rain advisory without its {int(ex['n_removed'])} outlier station-events "
             "(|effect| > 50%; all Gangnam-area stations on 2022-09-05, +71% to +276%).\n"
             "LightGBM's lag-21/28 inputs fell on a public holiday and a masked day, so its baseline collapsed; "
             "SARIMAX and TiDE put the same events near 0.\n"
             "Heavy rain warning covers only 6 alert days: treat as indicative. "
             "CI resamples alert days (all stations starting the same day move together).",
             fontsize=8.8, color=TEXT2, ha="left", va="top", linespacing=1.5)
    out = FIG / "fig02_effect_forest_en.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


# ---------------------------------------------------------------- fig04 단순 효과 그림 (발표 본문용)
SIMPLE_LABELS = ["한파 주의보급", "호우 주의보급", "폭염 경보급", "폭염 주의보급"]  # 호우 경보(6일)는 뺌
SIMPLE_NAME = {"한파 주의보급": "Cold wave\nadvisory", "호우 주의보급": "Heavy rain\nadvisory",
               "폭염 경보급": "Heatwave\nwarning", "폭염 주의보급": "Heatwave\nadvisory"}


def fig04(ef: pd.DataFrame):
    """fig02를 한 장 요약으로 줄인 그림: 유형 4개 x 모델 3개. LightGBM 호우 주의보는 이상치 제외 값."""
    def pick(lab, m):
        var = "excl_outlier" if (m == "LightGBM" and lab == OUTLIER["label"]) else "all"
        return ef[(ef["label"] == lab) & (ef["model"] == m) & (ef["variant"] == var)].iloc[0]

    dodge = {"SARIMAX": -0.24, "TiDE": 0.0, "LightGBM": 0.24}
    fig, ax = plt.subplots(figsize=(11, 6.2))
    fig.subplots_adjust(left=0.20, right=0.97, top=0.78, bottom=0.17)
    fig.text(0.0, 0.985, "Same answer from all three models", fontsize=19, fontweight="bold",
             ha="left", va="top")
    fig.text(0.0, 0.915, "Cold waves and heavy rain cut subway ridership; heatwaves barely move it.",
             fontsize=12.5, color=TEXT2, ha="left", va="top")

    ax.axvline(0, color=TEXT, lw=1.3, zorder=1)
    for i, lab in enumerate(SIMPLE_LABELS):
        ax.text(-0.02, i, SIMPLE_NAME[lab], transform=ax.get_yaxis_transform(),
                fontsize=13, fontweight="bold", ha="right", va="center", linespacing=1.15)
        for m in MODELS:
            e = pick(lab, m)
            y = i + dodge[m]
            mean, lo, hi = e["mean"] * 100, e["lo"] * 100, e["hi"] * 100
            ax.plot([lo, hi], [y, y], color=COLOR[m], lw=2.2, alpha=0.45, solid_capstyle="round", zorder=2)
            ax.plot([mean], [y], marker=MARKER[m], markersize=11, color=COLOR[m], markeredgecolor="white",
                    markeredgewidth=1.3, zorder=3)
            star = "*" if (m == "LightGBM" and lab == OUTLIER["label"]) else ""
            ax.text(1.6, y, f"{fmt_pct(e['mean'], 1, True)}%{star}", fontsize=11,
                    color=COLOR[m], fontweight="bold", ha="right", va="center")
        if i < len(SIMPLE_LABELS) - 1:
            ax.plot([-10.5, 0.7], [i + 0.5] * 2, color=LINE, lw=0.8, zorder=0)

    ax.set_ylim(len(SIMPLE_LABELS) - 0.5, -0.5)
    ax.set_yticks([])
    ax.set_xlim(-10.5, 2.0)
    ax.set_xticks(range(-10, 1, 2))
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%".replace("-", "−") if v else "0")
    ax.grid(axis="x", color=LINE, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="x", length=0, labelsize=11)
    ax.set_xlabel("Riders vs. expected (no-alert baseline)", fontsize=11, color=TEXT2, labelpad=8)
    ax.text(-10.3, -0.62, "← fewer riders", fontsize=10.5, color="#b5523b", ha="left", va="bottom")
    ax.legend(handles=legend_handles(markersize=10), loc="lower left", bbox_to_anchor=(-0.02, 1.07), ncol=3,
              frameon=False, fontsize=12, handletextpad=0.3, columnspacing=1.6)

    ex = ef[ef["variant"] == "excl_outlier"].iloc[0]
    raw = ef[(ef["model"] == "LightGBM") & (ef["label"] == OUTLIER["label"]) & (ef["variant"] == "all")].iloc[0]
    fig.text(0.0, 0.045,
             "Dot = mean change over the alert period, line = 95% CI. Train + 2024 events. "
             "Heavy rain warning (only 6 alert days) not shown.\n"
             f"* LightGBM without {int(ex['n_removed'])} Gangnam-area outliers on 2022-09-05 "
             f"(its lag inputs hit a holiday and a masked day); with them: {fmt_pct(raw['mean'], 1, True)}%.",
             fontsize=9.5, color=TEXT2, ha="left", va="top", linespacing=1.5)
    out = FIG / "fig04_effect_simple_en.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


# ---------------------------------------------------------------- fig03 구간 보정
def fig03(pl: pd.DataFrame):
    panels = [
        ("cover80", "80% interval coverage", "%", 0.80, (66, 100)),
        ("cover95", "95% interval coverage", "%", 0.95, (86, 100)),
        ("interval_width95", "95% interval width", "÷ forecast", None, (0, 0.62)),
        ("false_shock_rate", "False shock rate on normal days", "%", None, (0, 25)),
    ]
    fig, axes = plt.subplots(1, 4, figsize=(15, 6.0))
    fig.subplots_adjust(left=0.035, right=0.995, top=0.74, bottom=0.18, wspace=0.28)
    title_block(fig, "LightGBM's intervals are too narrow, so it over-flags normal days",
                "Normal-day (placebo) windows. Coverage should sit on the dashed target; narrow intervals below "
                "target turn ordinary noise into 'shocks'.", y=0.985)

    off = {"SARIMAX": -0.26, "TiDE": 0.0, "LightGBM": 0.26}
    xs = np.arange(len(SPLITS))
    for ax, (key, title, unit, target, ylim) in zip(axes, panels):
        is_pct = unit == "%"
        scale = 100 if is_pct else 1
        if target is not None:
            ax.axhline(target * 100, color=TEXT2, lw=1, ls=(0, (4, 3)), zorder=1)
            ax.text(-0.52, target * 100 - (ylim[1] - ylim[0]) * 0.012, f"target {target * 100:.0f}",
                    fontsize=9, color=TEXT2, ha="left", va="top")
        for m in MODELS:
            for xi, (sk, _, _) in zip(xs, SPLITS):
                v = pl[(pl["model"] == m) & (pl["split"] == sk)][key]
                v = v.iloc[0] if len(v) else np.nan
                x = xi + off[m]
                if pd.isna(v):
                    ax.text(x, ylim[0] + (ylim[1] - ylim[0]) * 0.03, "n/a", fontsize=8.5, color=TEXT3,
                            ha="center", va="bottom", rotation=90)
                    continue
                val = v * scale
                label = f"{val:.1f}" if is_pct else f"{val:.2f}"
                if target is not None:  # 점: 목표선에서의 거리가 핵심
                    ax.plot([x, x], [target * 100, val], color=COLOR[m], lw=1.5, alpha=0.45, zorder=2)
                    ax.plot([x], [val], marker=MARKER[m], markersize=8.5, color=COLOR[m],
                            markeredgecolor="white", markeredgewidth=1, zorder=3)
                    below = val < target * 100
                    ax.text(x, val + (-0.9 if below else 0.7) * (ylim[1] - ylim[0]) / 30, label, fontsize=8.5,
                            ha="center", va="top" if below else "bottom", color=TEXT)
                else:  # 막대: 0부터의 크기
                    ax.bar(x, val, width=0.24, color=COLOR[m], edgecolor="white", linewidth=1.5, zorder=2)
                    ax.text(x, val + (ylim[1] - ylim[0]) * 0.012, label, fontsize=8.5, ha="center",
                            va="bottom", color=TEXT)
        ax.set_title(title, fontsize=12, fontweight="bold", loc="left", pad=22)
        ax.text(0, 1.03, unit if unit != "%" else "percent", transform=ax.transAxes, fontsize=9, color=TEXT2,
                ha="left", va="bottom")
        ax.set_xticks(xs, [f"{n}\n{s}" for _, n, s in SPLITS], fontsize=10)
        ax.set_xlim(-0.55, len(SPLITS) - 0.45)
        ax.set_ylim(*ylim)
        ax.grid(axis="y", color=LINE, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        for s in ["top", "right", "left"]:
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0, labelsize=9.5)

    fig.legend(handles=legend_handles(), loc="upper left", bbox_to_anchor=(0.0, 0.90), ncol=3, frameon=False,
               fontsize=10.5, handletextpad=0.3, columnspacing=1.4)
    fig.text(0.0, 0.03,
             "Coverage = share of hourly bins inside the interval. Width = 95% interval width ÷ forecast.  "
             "False shock = normal window with 2 consecutive bins below the 95% interval.  "
             "\n"
             "2024 was used for early stopping by TiDE and LightGBM.  "
             "Because shock rates depend on interval width, compare each model's event shock rate with its own "
             "false shock rate, not across models.",
             fontsize=8.8, color=TEXT2, ha="left", va="top", linespacing=1.5)
    out = FIG / "fig03_interval_calibration_en.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def main():
    FIG.mkdir(parents=True, exist_ok=True)
    pl = placebo_table()
    ef = effect_table()
    num = pd.concat([pl.assign(table="placebo"), ef.assign(table="effect")], ignore_index=True)
    num.to_csv(FIG / "model_compare_numbers.csv", index=False, encoding="utf-8-sig")
    for f in (fig01(pl), fig02(ef), fig03(pl), fig04(ef)):
        print("saved", f.relative_to(ROOT))


if __name__ == "__main__":
    main()
