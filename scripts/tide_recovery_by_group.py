"""TiDE 결과로 역 유형별 회복을 비교하는 발표용 그림·표 (영어). 모델·GPU 필요 없음.

  python scripts/tide_recovery_by_group.py

읽는 파일 (results/tide/)
  event_metrics.csv               이벤트별 지표 (역 유형, 충격 판정, 회복 시간 m=2)
  tide_event_predictions.csv.gz   이벤트·회복 구간의 시간대별 실제·기준선

출력
  figures/tide/fig13_recovery_by_group_en.png    특보 중 → 종료 후 0~24h → 24~48h 평균 변화, 역 유형별 선 (모든 이벤트)
  figures/tide/table04_recovery_by_group_en.png  충격이 감지된 이벤트의 회복 통계 (기존 정의: 95% 구간 안 6시간대 연속)
  results/tide/recovery_by_group.csv             위 두 그림의 숫자

회복을 깨끗하게 보려고 두 종류의 이벤트를 뺀다 (그림·표 모두).
  - 종료 후 48시간 안에 같은 역에서 다른 특보(종류·등급 무관)가 시작한 이벤트: 회복 구간에 다음 특보 효과가 섞임
    (폭염 경보 47%, 폭염 주의보 21%, 호우 경보 16%, 호우 주의보 10%, 한파 5%)
  - 7일 상한에 걸려 잘린 긴 이벤트(long_event): '종료 후' 구간이 실제로는 아직 특보 중
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "tide"
FIG = ROOT / "figures" / "tide"

NB = 19                      # 하루 시간대 수
BOOT_ITER, SEED = 1000, 0
MIN_SHOCKED = 10             # 충격 이벤트가 이보다 적은 칸은 표에서 흐리게

TEXT, TEXT2, TEXT3, LINE, BAND = "#191919", "#666666", "#8c8c8c", "#d9d9d9", "#f5f5f5"
LABELS = ["한파 주의보급", "호우 주의보급", "호우 경보급", "폭염 경보급", "폭염 주의보급"]
LABEL_EN = {"폭염 주의보급": "Heatwave advisory", "폭염 경보급": "Heatwave warning",
            "한파 주의보급": "Cold wave advisory", "호우 주의보급": "Heavy rain advisory",
            "호우 경보급": "Heavy rain warning"}
GROUPS = ["Residential", "Mixed", "Employment", "Commercial & Leisure"]
GROUP_EN = {"Employment": "Business", "Commercial & Leisure": "Commercial & leisure",
            "Mixed": "Mixed", "Residential": "Residential"}
# fig12(tide_station_analysis.py)와 같은 역 유형 색
GCOL = {"Employment": "#257de0", "Commercial & Leisure": "#ee7fac", "Mixed": "#f2a600", "Residential": "#008a17"}
GMARK = {"Residential": "o", "Mixed": "s", "Employment": "D", "Commercial & Leisure": "^"}
WINDOWS = [("event", "During\nalert"), ("rec1", "0–24 h\nafter"), ("rec2", "24–48 h\nafter")]

plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "savefig.dpi": 200, "savefig.bbox": "tight",
                     "axes.edgecolor": LINE, "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT})


# ---------------------------------------------------------------- 데이터
def load():
    allv = pd.read_csv(RES / "event_metrics.csv", encoding="utf-8-sig")
    for c in ("start", "end"):
        allv[c] = pd.to_datetime(allv[c])
    em = allv[allv["include_main"].astype(bool)].copy()
    em["origin_date"] = em["origin_date"].astype(str).str[:10]
    # 종료 후 48시간 안에 같은 역에서 다른 특보가 시작했나 (모든 이벤트 대상, 주 분석 밖 이벤트 포함)
    by_st = {st: g["start"].values for st, g in allv.groupby("station")}
    nxt = [((by_st[r.station] > np.datetime64(r.end)) &
            (by_st[r.station] <= np.datetime64(r.end + pd.Timedelta(hours=48)))).any() for r in em.itertuples()]
    em["next_alert_48h"] = nxt
    em["clean"] = ~em["next_alert_48h"] & ~em["long_event"].astype(bool)
    print("clean share by type:\n", em.groupby("label")["clean"].mean().round(3).to_string())
    em = em[em["clean"]].copy()
    pr = pd.read_csv(RES / "tide_event_predictions.csv.gz", encoding="utf-8-sig",
                     usecols=["event_id", "step", "phase", "y", "yhat"])
    pr = pr[pr["event_id"].isin(em["event_id"])]
    return em, pr


def window_pct(em: pd.DataFrame, pr: pd.DataFrame) -> pd.DataFrame:
    """이벤트마다 구간별 Σ(실제−기준선)/Σ기준선. 회복 구간은 종료 직후 19개 시간대씩 두 묶음."""
    L = em.set_index("event_id")["event_steps_used"]
    pr = pr.copy()
    pr["L"] = pr["event_id"].map(L)
    rel = pr["step"] - pr["L"]
    pr["win"] = np.select([rel < 0, rel < NB, rel < 2 * NB], ["event", "rec1", "rec2"], "other")
    pr = pr[pr["win"] != "other"]
    g = pr.assign(gap=pr["y"] - pr["yhat"]).groupby(["event_id", "win"])
    w = g.agg(gap=("gap", "sum"), yhat=("yhat", "sum"), bins=("y", "size")).reset_index()
    w = w[(w["win"] == "event") | (w["bins"] == NB)]   # 다음 이벤트 등으로 잘린 회복 구간은 뺀다
    w["pct"] = w["gap"] / w["yhat"].clip(lower=1)
    return w.merge(em[["event_id", "label", "group", "origin_date"]], on="event_id")


def cluster_ci(df: pd.DataFrame, rng) -> tuple[float, float]:
    groups = [g["pct"].values for _, g in df.groupby("origin_date")]
    k = len(groups)
    if k < 2:
        return np.nan, np.nan
    stats = [np.concatenate([groups[i] for i in rng.integers(0, k, k)]).mean() for _ in range(BOOT_ITER)]
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))


def trajectory_table(w: pd.DataFrame) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    rows = []
    for lab in LABELS:
        for gname in GROUPS:
            for win, _ in WINDOWS:
                d = w[(w["label"] == lab) & (w["group"] == gname) & (w["win"] == win)]
                lo, hi = cluster_ci(d, rng)
                rows.append(dict(table="trajectory", label=lab, group=gname, window=win, n=len(d),
                                 n_days=d["origin_date"].nunique(), mean=d["pct"].mean(), lo=lo, hi=hi))
    return pd.DataFrame(rows)


def recovery_table(em: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for lab in LABELS:
        for gname in GROUPS:
            d = em[(em["label"] == lab) & (em["group"] == gname)]
            s = d[d["shock_detected"].astype(bool)]
            cens = s["rec_censored_m2"].astype(bool)
            h = s.loc[~cens, "rec_hours_m2"]
            rows.append(dict(table="recovery", label=lab, group=gname, n=len(d), n_shocked=len(s),
                             shock_rate=len(s) / len(d) if len(d) else np.nan,
                             immediate=(h == 0).sum() / len(s) if len(s) else np.nan,
                             within12=((h > 0) & (h <= 12)).sum() / len(s) if len(s) else np.nan,
                             over12=(h > 12).sum() / len(s) if len(s) else np.nan,
                             censored=cens.mean() if len(s) else np.nan,
                             mean_hours=h.mean() if len(h) else np.nan))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 그래프
def fig_trajectory(tr: pd.DataFrame, em: pd.DataFrame):
    fig, axes = plt.subplots(1, len(LABELS), figsize=(16, 5.6), sharey=True)
    fig.subplots_adjust(left=0.05, right=0.995, top=0.74, bottom=0.2, wspace=0.08)
    fig.text(0.0, 0.985, "After the alert ends: the cold-wave dip fades within a day, the heavy-rain dip within two",
             fontsize=16, fontweight="bold", ha="left", va="top")
    fig.text(0.0, 0.925, "Mean change vs. TiDE counterfactual baseline, (actual − baseline) / baseline, "
             "with 95% cluster-bootstrap CI. Train + 2024 station-events with a clean 48 h after-window, "
             "shocked or not.",
             fontsize=10.5, color=TEXT2, ha="left", va="top")

    off = dict(zip(GROUPS, np.linspace(-0.18, 0.18, len(GROUPS))))
    xs = np.arange(len(WINDOWS))
    for ax, lab in zip(axes, LABELS):
        n_ev = int((em["label"] == lab).sum())
        n_days = em.loc[em["label"] == lab, "origin_date"].nunique()
        thin = lab == "호우 경보급"
        ax.axhline(0, color=TEXT2, lw=1, zorder=1)
        for gname in GROUPS:
            d = tr[(tr["label"] == lab) & (tr["group"] == gname)].set_index("window").reindex([w for w, _ in WINDOWS])
            x = xs + off[gname]
            m, lo, hi = d["mean"].values * 100, d["lo"].values * 100, d["hi"].values * 100
            ax.plot(x, m, color=GCOL[gname], lw=2, zorder=3, alpha=0.5 if thin else 1)
            ax.vlines(x, lo, hi, color=GCOL[gname], lw=1.6, alpha=0.35 if thin else 0.55, zorder=2)
            ax.plot(x, m, lw=0, marker=GMARK[gname], markersize=7.5, color=GCOL[gname], markeredgecolor="white",
                    markeredgewidth=1, zorder=4, alpha=0.5 if thin else 1)
        ax.set_title(LABEL_EN[lab], fontsize=12, fontweight="bold", loc="left", pad=20,
                     color=TEXT2 if thin else TEXT)
        sub = f"n = {n_ev:,} · {n_days} alert days" + ("  (too few days: indicative)" if thin else "")
        ax.text(0, 1.015, sub, transform=ax.transAxes, fontsize=9, color=TEXT2, ha="left", va="bottom")
        ax.set_xticks(xs, [t for _, t in WINDOWS], fontsize=9.5)
        ax.set_xlim(-0.5, len(WINDOWS) - 0.5)
        ax.axvspan(-0.5, 0.5, color=BAND, zorder=0, lw=0)
        ax.grid(axis="y", color=LINE, lw=0.6, zorder=0)
        ax.set_axisbelow(True)
        for s in ["top", "right", "left"]:
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0, labelsize=9.5)
    lo_all = np.nanmin(tr.loc[tr["label"] != "호우 경보급", "lo"]) * 100
    hi_all = np.nanmax(tr.loc[tr["label"] != "호우 경보급", "hi"]) * 100
    y0, y1 = 2 * np.floor((lo_all - 0.5) / 2), 2 * np.ceil((hi_all + 0.5) / 2)
    axes[0].set_ylim(y0, y1)
    axes[0].set_yticks(np.arange(y0, y1 + 0.1, 2))
    axes[0].yaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%".replace("-", "−") if round(v) else "0")

    handles = [Line2D([], [], color=GCOL[g], marker=GMARK[g], lw=2, markersize=7.5, markeredgecolor="white",
                      label=GROUP_EN[g]) for g in GROUPS]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.885), ncol=4, frameon=False,
               fontsize=10.5, handletextpad=0.4, columnspacing=1.6)
    fig.text(0.0, 0.045,
             "During alert = all alert days of the event. After = the 19 hourly bins (one service day) right after "
             "the alert ends. Excluded: events followed by another alert at the same station within 48 h\n"
             "(47% of heatwave warnings) and events longer than the 7-day cap. CI resamples alert days "
             "(stations starting the same day move together). Heavy-rain-warning cells hold 1–8 events and may run "
             "off the scale.",
             fontsize=8.8, color=TEXT2, ha="left", va="top", linespacing=1.5)
    out = FIG / "fig13_recovery_by_group_en.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


# ---------------------------------------------------------------- 표
def fig_table(rc: pd.DataFrame):
    cols = [("n", "Events", lambda v: f"{int(v):,}"),
            ("n_shocked", "Shocked", lambda v: f"{int(v):,}"),
            ("shock_rate", "Shock\nrate (%)", lambda v: f"{v * 100:.0f}"),
            ("immediate", "Back by\nalert end (%)", None),
            ("within12", "Back in\n1–12 h (%)", None),
            ("over12", "Back after\n12 h (%)", None),
            ("censored", "Not back\nin 48 h (%)", None),
            ("mean_hours", "Mean hours\nto recover", lambda v: "–" if pd.isna(v) else f"{v:.1f}")]
    pct_cols = {"immediate", "within12", "over12", "censored"}

    row_h, head_h, grp_h = 0.045, 0.085, 0.05
    n_rows = len(LABELS) * len(GROUPS)
    total = head_h + n_rows * row_h + len(LABELS) * grp_h
    fig = plt.figure(figsize=(12.5, 10.2))
    ax = fig.add_axes([0, 0, 1, 0.91])
    ax.set_xlim(0, 1)
    ax.set_ylim(-total - 0.01, 0.005)
    ax.axis("off")
    fig.text(0.0, 0.995, "Recovery after a shock, by station type", fontsize=16, fontweight="bold", va="top")
    fig.text(0.0, 0.962, "Shocked = below the 95% interval for 2+ consecutive bins. Recovery = back inside it for "
             "6 consecutive bins, observed for 2 days. Clean 48 h after-window only.",
             fontsize=10.5, color=TEXT2, va="top")

    x0 = 0.27
    wc = (1 - x0) / len(cols)
    y = 0
    ax.text(0.01, -head_h / 2, "Alert / station type", fontsize=10.5, color=TEXT2, va="center")
    for j, (_, head, _) in enumerate(cols):
        ax.text(x0 + wc * (j + 0.5), -head_h / 2, head, fontsize=10, fontweight="bold", ha="center", va="center",
                linespacing=1.1)
    y -= head_h + 0.012
    ax.plot([0, 1], [y, y], color=TEXT, lw=1.2)

    for lab in LABELS:
        ax.text(0.01, y - grp_h / 2, LABEL_EN[lab], fontsize=11.5, fontweight="bold", va="center")
        y -= grp_h
        for gname in GROUPS:
            r = rc[(rc["label"] == lab) & (rc["group"] == gname)].iloc[0]
            few = r["n_shocked"] < MIN_SHOCKED
            cy = y - row_h / 2
            ax.plot([0.03], [cy], marker=GMARK[gname], color=GCOL[gname], markersize=7.5, markeredgecolor="white")
            ax.text(0.05, cy, GROUP_EN[gname], fontsize=10.5, va="center")
            for j, (key, _, f) in enumerate(cols):
                cx = x0 + wc * j
                v = r[key]
                if key in pct_cols:
                    txt = "–" if pd.isna(v) else f"{v * 100:.0f}"
                    if not pd.isna(v) and not few and v > 0:   # 비율 칸: 값만큼 옅은 막대
                        ax.add_patch(plt.Rectangle((cx + 0.008, y - row_h + 0.008), (wc - 0.016) * v,
                                                   row_h - 0.016, facecolor="#e3edf9", edgecolor="none"))
                else:
                    txt = f(v)
                color = TEXT3 if few and key not in ("n", "n_shocked", "shock_rate") else TEXT
                ax.text(cx + wc / 2, cy, txt, fontsize=10.5, ha="center", va="center", color=color)
            y -= row_h
        ax.plot([0, 1], [y, y], color=LINE, lw=0.8)

    fig.text(0.0, -0.02,
             "Recovery columns are shares of shocked events. "
             f"Grey numbers: fewer than {MIN_SHOCKED} shocked events in the cell — do not compare. "
             "Shaded bars are drawn to scale (0–100%).\n"
             "'Back by alert end' = already inside the interval when the alert ended (0 h). Recovery time depends on "
             "the interval width, so read it as 'how fast', not as an effect size.",
             fontsize=8.8, color=TEXT2, ha="left", va="top", linespacing=1.5)
    out = FIG / "table04_recovery_by_group_en.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def main():
    em, pr = load()
    w = window_pct(em, pr)
    tr = trajectory_table(w)
    rc = recovery_table(em)
    pd.concat([tr, rc], ignore_index=True).to_csv(RES / "recovery_by_group.csv", index=False, encoding="utf-8-sig")
    for f in (fig_trajectory(tr, em), fig_table(rc)):
        print("saved", f.relative_to(ROOT))


if __name__ == "__main__":
    main()
