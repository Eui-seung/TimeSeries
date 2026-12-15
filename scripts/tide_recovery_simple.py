"""회복 결과를 한눈에 보는 발표용 그림 2장 (영어). results/tide/recovery_by_group.csv만 읽는다.

  python scripts/tide_recovery_simple.py   (먼저 scripts/tide_recovery_by_group.py로 CSV를 만든다)

출력 (figures/tide/)
  fig17_recovery_heatmap_en.png   남은 감소폭 히트맵: 한파·호우 주의보 x 역 유형 x (특보 중 / 종료 후 1일 / 2일)
                                  모든 이벤트(충격 여부 무관). 95% CI가 0을 포함하면 회색 = 평소와 구분 안 됨
  fig18_recovery_speed_en.png     충격이 감지된 이벤트의 회복 속도 비율 (즉시 / 12시간 이내 / 12시간 이상)
                                  평균 시간 대신 비율: 회복 시간은 대부분 0이라 평균이 소수 이벤트에 끌려감

폭염은 특보 중 감소가 0 근처라 회복을 볼 대상이 없고, 호우 경보는 표본이 적어(5일) 둘 다 뺀다.
fig18은 충격 이벤트가 MIN_SHOCKED 건 이상인 칸만 그린다.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "tide"
FIG = ROOT / "figures" / "tide"

TEXT, TEXT2, TEXT3, LINE = "#191919", "#666666", "#9a9a9a", "#d9d9d9"
LABELS = ["한파 주의보급", "호우 주의보급"]
LABEL_EN = {"한파 주의보급": "Cold wave advisory", "호우 주의보급": "Heavy rain advisory"}
GROUPS = ["Residential", "Mixed", "Employment", "Commercial & Leisure"]
GROUP_EN = {"Residential": "Residential", "Mixed": "Mixed", "Employment": "Business",
            "Commercial & Leisure": "Commercial & leisure"}
WINDOWS = [("event", "During\nalert"), ("rec1", "Day 1\nafter"), ("rec2", "Day 2\nafter")]
MIN_SHOCKED = 15

RED = LinearSegmentedColormap.from_list("red", ["#fde3dc", "#e8735a", "#b32d1a"])
VMAX = 7.0  # % 감소 최대 (색 포화)
GREY_BG, BLUE_BG = "#f2f2f2", "#dcebf7"

plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "savefig.dpi": 200, "savefig.bbox": "tight",
                     "text.color": TEXT})


def fmt(v):
    return f"{v:+.1f}%".replace("-", "−") if abs(v) >= 0.05 else "0.0%"


# ---------------------------------------------------------------- fig17 히트맵
def fig17(d: pd.DataFrame):
    t = d[d["table"] == "trajectory"].set_index(["label", "group", "window"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 5.6))
    fig.subplots_adjust(left=0.17, right=0.99, top=0.72, bottom=0.21, wspace=0.08)
    fig.text(0.0, 0.99, "Cold-wave dip is gone the next day; heavy-rain dip lasts one more day",
             fontsize=17, fontweight="bold", ha="left", va="top")
    fig.text(0.0, 0.915, "Ridership vs. expected (no-alert baseline), by station type. "
             "Grey = not different from a normal day.", fontsize=12, color=TEXT2, ha="left", va="top")

    for p, (ax, lab) in enumerate(zip(axes, LABELS)):
        for i, g in enumerate(GROUPS):
            for j, (w, _) in enumerate(WINDOWS):
                r = t.loc[(lab, g, w)]
                v, lo, hi = r["mean"] * 100, r["lo"] * 100, r["hi"] * 100
                if hi < 0:  # 평소보다 확실히 감소
                    bg = RED(min(-v / VMAX, 1.0))
                    fg = "white" if -v > 3.5 else TEXT
                    weight, size = "bold", 15
                elif lo > 0:  # 평소보다 확실히 증가 (반등)
                    bg, fg, weight, size = BLUE_BG, "#2a6db0", "bold", 15
                else:  # 평소와 구분 안 됨 = 회복
                    bg, fg, weight, size = GREY_BG, TEXT3, "normal", 13
                ax.add_patch(plt.Rectangle((j + 0.04, i + 0.04), 0.92, 0.92, facecolor=bg, edgecolor="none"))
                ax.text(j + 0.5, i + 0.5, fmt(v), ha="center", va="center", fontsize=size, color=fg,
                        fontweight=weight)
            if p == 0:
                ax.text(-0.08, i + 0.5, GROUP_EN[g], ha="right", va="center", fontsize=12.5)
        ax.set_xlim(0, 3)
        ax.set_ylim(len(GROUPS), 0)
        ax.axis("off")
        ax.text(1.5, -0.62, LABEL_EN[lab], ha="center", va="bottom", fontsize=14, fontweight="bold")
        for j, (_, wl) in enumerate(WINDOWS):
            ax.text(j + 0.5, len(GROUPS) + 0.12, wl, ha="center", va="top", fontsize=11.5,
                    color=TEXT if j == 0 else TEXT2, linespacing=1.15)

    # 범례
    items = [(RED(0.75), "Fewer riders than normal"), (GREY_BG, "Back to normal (95% CI includes 0)"),
             (BLUE_BG, "More riders than normal (rebound)")]
    x = 0.0
    for c, txt in items:
        fig.patches.append(plt.Rectangle((x, 0.035), 0.018, 0.035, facecolor=c, transform=fig.transFigure,
                                         figure=fig, edgecolor="none"))
        fig.text(x + 0.024, 0.052, txt, fontsize=10.5, color=TEXT2, va="center")
        x += 0.30
    fig.text(0.0, -0.005, "TiDE baseline, train + 2024 events, shocked or not. Day 1 / Day 2 = first / second "
             "service day after the alert ends. Excludes events followed by another alert within 48 h.",
             fontsize=9, color=TEXT2, va="top")
    out = FIG / "fig17_recovery_heatmap_en.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


# ---------------------------------------------------------------- fig18 회복 속도
def fig18(d: pd.DataFrame):
    r = d[d["table"] == "recovery"].set_index(["label", "group"])
    rows = [(lab, g) for lab in LABELS for g in GROUPS]
    cats = [("immediate", "Right away", "#2e8b57"), ("within12", "Within 12 h", "#9fd3a8"),
            ("over12", "Over 12 h", "#f0a35e")]

    ys, y, prev = [], 0.0, None
    for lab, _ in rows:
        if prev is not None and lab != prev:
            y += 0.7
        ys.append(y)
        y += 1
        prev = lab

    fig, ax = plt.subplots(figsize=(12, 6.2))
    fig.subplots_adjust(left=0.27, right=0.90, top=0.76, bottom=0.10)
    fig.text(0.0, 0.99, "Most hit stations recover right away; heavy rain at mixed stations is slower",
             fontsize=17, fontweight="bold", ha="left", va="top")
    fig.text(0.0, 0.925, "Of the station-events with a detected shock: how fast did ridership return "
             "inside the normal range after the alert ended?", fontsize=12, color=TEXT2, ha="left", va="top")

    for (lab, g), yy in zip(rows, ys):
        e = r.loc[(lab, g)]
        n = int(e["n_shocked"]) if pd.notna(e["n_shocked"]) else 0
        ax.text(-0.02, yy, GROUP_EN[g], transform=ax.get_yaxis_transform(), ha="right", va="center",
                fontsize=12, color=TEXT if n >= MIN_SHOCKED else TEXT3)
        if n < MIN_SHOCKED:
            ax.barh(yy, 100, height=0.7, color="#f5f5f5", edgecolor="none")
            ax.text(50, yy, f"too few shocked events (n = {n})", ha="center", va="center", fontsize=10.5,
                    color=TEXT3, style="italic")
            continue
        left = 0.0
        for key, _, c in cats:
            v = float(e[key]) * 100 if pd.notna(e[key]) else 0.0
            if v <= 0:
                continue
            ax.barh(yy, v, left=left, height=0.7, color=c, edgecolor="white", linewidth=1.5)
            if v >= 7:
                ax.text(left + v / 2, yy, f"{v:.0f}%", ha="center", va="center", fontsize=12,
                        fontweight="bold", color="white" if key == "immediate" else TEXT)
            left += v
        ax.text(101.5, yy, f"n = {n}", ha="left", va="center", fontsize=10.5, color=TEXT2)

    for lab in LABELS:
        yy = [y for (l, _), y in zip(rows, ys) if l == lab]
        ax.text(-0.36, min(yy) - 0.75, LABEL_EN[lab], transform=ax.get_yaxis_transform(), ha="left",
                va="center", fontsize=13.5, fontweight="bold")

    ax.set_xlim(0, 100)
    ax.set_ylim(max(ys) + 0.6, min(ys) - 1.1)
    ax.axis("off")
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in cats]
    fig.legend(handles, [t for _, t, _ in cats], loc="upper left", bbox_to_anchor=(0.27, 0.86), ncol=3,
               frameon=False, fontsize=11.5, handlelength=1.2, columnspacing=1.8)
    fig.text(0.0, 0.03, f"Shock = 2 consecutive hourly bins below the TiDE 95% interval. Recovered = 6 consecutive "
             f"bins back inside it. Rows with fewer than {MIN_SHOCKED} shocked events are not drawn.\n"
             "Train + 2024 events; excludes events followed by another alert within 48 h. "
             "Heatwaves (no clear dip) and heavy rain warnings (5 alert days) not shown.",
             fontsize=9, color=TEXT2, va="top", linespacing=1.5)
    out = FIG / "fig18_recovery_speed_en.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def main():
    d = pd.read_csv(RES / "recovery_by_group.csv", encoding="utf-8-sig")
    for f in (fig17(d), fig18(d)):
        print("saved", f.relative_to(ROOT))


if __name__ == "__main__":
    main()
