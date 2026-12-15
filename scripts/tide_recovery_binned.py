"""fig17(하루 단위 히트맵)을 몇 개 시간 구간으로 쪼갠 발표용 그림 (영어). TiDE 결과만 읽는다.

  python scripts/tide_recovery_binned.py

시간 단위 그래프(fig14·15)는 칸이 너무 많고 잡음이 커서, 미리 정한 몇 구간으로 묶는다.
  호우 주의보: 특보가 시간 단위라 종료 시각이 제각각 -> '종료 후 경과 시간'으로 나눈다
               특보 중 / 0–3h / 3–6h / 6–12h / 12–24h / 24–48h
  한파 주의보: 특보가 일 단위라 항상 자정에 끝남 -> '경과 시간' = 다음 날 시각. 그래서 다음 날 시각대로 나눈다
               특보 중 / 다음 날 첫차(~07) / 출근(07–09) / 낮(09–18) / 퇴근(18–20) / 저녁(20–24) / 2일째

값 = Σ(실제−기준선) / Σ기준선 (칸 안의 이벤트·시간대를 모두 더한 뒤 나눔).
색: 95% CI(같은 날 시작한 이벤트를 묶은 cluster bootstrap)가 0 아래면 빨강, 0 위면 파랑, 0을 포함하면 회색.
이벤트는 tide_recovery_by_group.load()와 같은 '깨끗한' 이벤트 (fig13·17과 같음).

출력: figures/tide/fig19_recovery_binned_en.png, results/tide/recovery_binned.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tide_recovery_hourly as rh  # noqa: E402
from tide_recovery_simple import BLUE_BG, GREY_BG, RED, VMAX, fmt  # noqa: E402

ROOT, RES, FIG = rh.ROOT, rh.RES, rh.FIG
TEXT, TEXT2, TEXT3 = rh.TEXT, rh.TEXT2, "#9a9a9a"
NB = rh.NB
GROUPS = rh.GROUPS
GROUP_EN = {"Residential": "Residential", "Mixed": "Mixed", "Employment": "Business",
            "Commercial & Leisure": "Commercial\n& leisure"}

RAIN, COLD = "호우 주의보급", "한파 주의보급"
RAIN_BINS = [("during", "During\nalert"), ("e0", "0–3 h"), ("e3", "3–6 h"), ("e6", "6–12 h"),
             ("e12", "12–24 h"), ("e24", "24–48 h")]
COLD_BINS = [("during", "During\nalert"), ("n_early", "Before\n07"), ("n_am", "07–09\ncommute"),
             ("n_day", "09–18\ndaytime"), ("n_pm", "18–20\ncommute"), ("n_eve", "20–24\nevening"),
             ("day2", "Day 2")]

plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "savefig.dpi": 200, "savefig.bbox": "tight",
                     "text.color": TEXT})


def assign_bins(pr: pd.DataFrame) -> pd.DataFrame:
    rel = pr["step"] - pr["event_steps_used"]
    win = pd.Series(np.nan, index=pr.index, dtype=object)

    # 호우: 종료 후 경과 시간
    r = pr["label"] == RAIN
    el = (pr["clock"] - pd.to_datetime(pr["end"])) / pd.Timedelta(hours=1)
    win[r & (rel < 0)] = "during"
    for key, a, b in [("e0", 0, 3), ("e3", 3, 6), ("e6", 6, 12), ("e12", 12, 24), ("e24", 24, 48)]:
        win[r & (rel >= 0) & (el >= a) & (el < b)] = key

    # 한파: 다음 날 시각대 (종료 = 자정)
    c = pr["label"] == COLD
    h = pr["hour"]
    nxt = c & rel.between(0, NB - 1)
    win[c & (rel < 0)] = "during"
    for key, a, b in [("n_early", 0, 7), ("n_am", 7, 9), ("n_day", 9, 18), ("n_pm", 18, 20), ("n_eve", 20, 24)]:
        win[nxt & (h >= a) & (h < b)] = key
    win[c & rel.between(NB, 2 * NB - 1)] = "day2"

    out = pr.assign(win=win)
    return out[out["win"].notna()]


def heat_panel(ax, t: pd.DataFrame, lab: str, bins, title: str, sub: str, n_by_group, show_rows: bool):
    for i, g in enumerate(GROUPS):
        for j, (key, _) in enumerate(bins):
            r = t[(t["label"] == lab) & (t["group"] == g) & (t["win"] == key)]
            if r.empty:
                continue
            r = r.iloc[0]
            v, lo, hi = r["pct"] * 100, r["lo"] * 100, r["hi"] * 100
            if hi < 0:
                bg, fg, wt, fs = RED(min(-v / VMAX, 1.0)), ("white" if -v > 3.5 else TEXT), "bold", 13
            elif lo > 0:
                bg, fg, wt, fs = BLUE_BG, "#2a6db0", "bold", 13
            else:
                bg, fg, wt, fs = GREY_BG, TEXT3, "normal", 11.5
            ax.add_patch(plt.Rectangle((j + 0.04, i + 0.05), 0.92, 0.90, facecolor=bg, edgecolor="none"))
            ax.text(j + 0.5, i + 0.5, fmt(v).replace("%", ""), ha="center", va="center", fontsize=fs, color=fg,
                    fontweight=wt)
        if show_rows:
            ax.text(-0.12, i + 0.5, GROUP_EN[g], ha="right", va="center", fontsize=12, linespacing=1.1)
        ax.text(len(bins) + 0.08, i + 0.5, f"n={n_by_group.get(g, 0)}", ha="left", va="center", fontsize=9.5,
                color=TEXT2)
    # 특보 중 / 종료 후 구분선
    ax.plot([1, 1], [-0.05, len(GROUPS) + 0.05], color=TEXT, lw=1.2)
    for j, (_, wl) in enumerate(bins):
        ax.text(j + 0.5, len(GROUPS) + 0.12, wl, ha="center", va="top", fontsize=10.5,
                color=TEXT if j == 0 else TEXT2, linespacing=1.15)
    ax.text(0, -0.95, title, ha="left", va="bottom", fontsize=14, fontweight="bold")
    ax.text(0, -0.42, sub, ha="left", va="bottom", fontsize=10.5, color=TEXT2)
    ax.text(1.05, -0.04, "after the alert ends →", ha="left", va="bottom", fontsize=10, color=TEXT2,
            style="italic")
    ax.set_xlim(0, len(bins) + 0.7)
    ax.set_ylim(len(GROUPS), 0)
    ax.axis("off")


def main():
    pr, em = rh.load()
    pr = assign_bins(pr[pr["label"].isin([RAIN, COLD])])
    t = rh.ratio_ci(pr, ["label", "group"], "win", np.random.default_rng(rh.SEED))
    t.to_csv(RES / "recovery_binned.csv", index=False, encoding="utf-8-sig")
    n = em.groupby(["label", "group"]).size()

    fig, axes = plt.subplots(1, 2, figsize=(15, 6.4), gridspec_kw=dict(width_ratios=[len(COLD_BINS) + 0.7,
                                                                                    len(RAIN_BINS) + 0.7]))
    fig.subplots_adjust(left=0.085, right=0.99, top=0.70, bottom=0.17, wspace=0.10)
    fig.text(0.0, 0.99, "Cold wave: back to normal by mid-morning.  Heavy rain: about half a day to recover.",
             fontsize=17, fontweight="bold", ha="left", va="top")
    fig.text(0.0, 0.925, "Ridership vs. expected (no-alert baseline), %, by station type. "
             "Grey = not different from a normal day.", fontsize=12, color=TEXT2, ha="left", va="top")

    heat_panel(axes[0], t, COLD, COLD_BINS, "Cold wave advisory",
               "Daily alert, ends at midnight → next day split by time of day", n[COLD], True)
    heat_panel(axes[1], t, RAIN, RAIN_BINS, "Heavy rain advisory",
               "Ends at any hour → split by hours since the alert ended", n[RAIN], False)

    items = [(RED(0.75), "Fewer riders than normal"), (GREY_BG, "Back to normal (95% CI includes 0)"),
             (BLUE_BG, "More riders than normal")]
    x = 0.0
    for c, txt in items:
        fig.patches.append(plt.Rectangle((x, 0.045), 0.014, 0.032, facecolor=c, transform=fig.transFigure,
                                         figure=fig, edgecolor="none"))
        fig.text(x + 0.019, 0.061, txt, fontsize=10.5, color=TEXT2, va="center")
        x += 0.24
    fig.text(0.0, 0.005, "TiDE baseline, train + 2024 events, shocked or not; excludes events followed by another "
             "alert within 48 h. No trains run 01–05 h, so a heavy-rain alert ending at night falls into the "
             "next morning's hours.", fontsize=9, color=TEXT2, va="top")
    out = FIG / "fig19_recovery_binned_en.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    print("saved", out.relative_to(ROOT))
    print(t.assign(pct=(t.pct * 100).round(1)).pivot_table(index=["label", "group"], columns="win",
                                                           values="pct").to_string())
    print(t.pivot_table(index=["label", "group"], columns="win", values="n_events").to_string())


if __name__ == "__main__":
    main()
