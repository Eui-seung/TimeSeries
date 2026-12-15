"""회복 결과를 역 유형을 합쳐(특보 유형별 하나) 보여주는 발표용 표·그림 (영어). TiDE 결과만 읽는다.

  python scripts/tide_recovery_pooled.py

역 유형 x 구간으로 쪼개면 칸마다 이벤트가 적어 숫자가 흔들린다. 그래서 유형별로 합친다.
이벤트·구간 정의는 fig13·17과 같다 (tide_recovery_by_group.load / window_pct).
  구간: 특보 중 / 종료 후 1일(19개 시간대) / 2일
  값  : 이벤트마다 Σ(실제−기준선)/Σ기준선, 그 평균. 95% CI = 같은 날 시작한 이벤트를 묶은 cluster bootstrap
  회복: 95% CI가 0을 포함하는 첫 구간 (TiDE는 평범한 날 평균 치우침이 +0.0~+0.3%라 0이 곧 '평소')

출력
  figures/tide/fig20_recovery_table_en.png   특보 유형 4개 x 구간 3개 + 회복 시점
  figures/tide/fig21_recovery_path_en.png    같은 숫자를 선 하나씩으로 (특보 중 -> 1일 -> 2일)
  results/tide/recovery_pooled.csv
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
import tide_recovery_by_group as rg  # noqa: E402
from tide_recovery_simple import BLUE_BG, GREY_BG, RED, VMAX  # noqa: E402

ROOT, RES, FIG = rg.ROOT, rg.RES, rg.FIG
TEXT, TEXT2, TEXT3, LINE = "#191919", "#666666", "#9a9a9a", "#d9d9d9"
LABELS = [("한파 주의보급", "Cold wave advisory"), ("호우 주의보급", "Heavy rain advisory"),
          ("폭염 경보급", "Heatwave warning"), ("폭염 주의보급", "Heatwave advisory")]
WINDOWS = [("event", "During alert"), ("rec1", "Day 1 after"), ("rec2", "Day 2 after")]
LINE_COLOR = {"한파 주의보급": "#2f6fd0", "호우 주의보급": "#0f9d8a", "폭염 경보급": "#e0a060",
              "폭염 주의보급": "#c9b49a"}

plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "savefig.dpi": 200, "savefig.bbox": "tight",
                     "text.color": TEXT})


def pct(v, digits=1):
    s = f"{v * 100:+.{digits}f}%"
    return ("0.0%" if s in ("+0.0%", "-0.0%") else s).replace("-", "−")


def compute() -> pd.DataFrame:
    em, pr = rg.load()
    w = rg.window_pct(em, pr)
    rng = np.random.default_rng(rg.SEED)
    rows = []
    for lab, _ in LABELS:
        for win, _ in WINDOWS:
            d = w[(w["label"] == lab) & (w["win"] == win)]
            lo, hi = rg.cluster_ci(d, rng)
            rows.append(dict(label=lab, window=win, n=len(d), n_days=d["origin_date"].nunique(),
                             mean=d["pct"].mean(), lo=lo, hi=hi))
    t = pd.DataFrame(rows)
    t.to_csv(RES / "recovery_pooled.csv", index=False, encoding="utf-8-sig")
    return t


def verdict(g: pd.DataFrame) -> tuple[str, str]:
    """(판정, 설명). 특보 중 감소가 확실하지 않으면 회복을 말하지 않는다."""
    ev = g[g["window"] == "event"].iloc[0]
    if ev["hi"] >= 0:
        return "No clear dip", "nothing to recover from"
    for win, name in WINDOWS[1:]:
        r = g[g["window"] == win].iloc[0]
        if r["lo"] <= 0 <= r["hi"]:
            return name.replace(" after", ""), "back to normal"
    return "After day 2", "still below normal"


def cell_style(r):
    if r["hi"] < 0:
        v = -r["mean"] * 100
        return RED(min(v / VMAX, 1.0)), ("white" if v > 3.5 else TEXT), "bold"
    if r["lo"] > 0:
        return BLUE_BG, "#2a6db0", "bold"
    return GREY_BG, TEXT3, "normal"


# ---------------------------------------------------------------- 표
def fig20(t: pd.DataFrame):
    fig = plt.figure(figsize=(12, 5.4))
    ax = fig.add_axes([0, 0, 1, 0.80])
    ax.set_xlim(0, 12)
    ax.set_ylim(len(LABELS) + 0.15, -0.75)
    ax.axis("off")
    fig.text(0.0, 0.995, "Cold-wave dip ends the next day; heavy-rain dip one day later",
             fontsize=17, fontweight="bold", ha="left", va="top")
    fig.text(0.0, 0.925, "Ridership vs. expected (no-alert TiDE baseline), all station types together. "
             "Grey = not different from a normal day.", fontsize=12, color=TEXT2, ha="left", va="top")

    x_lab, x0, cw, x_v = 0.05, 3.3, 1.95, 9.35
    for j, (_, name) in enumerate(WINDOWS):
        ax.text(x0 + cw * (j + 0.5), -0.35, name, ha="center", va="center", fontsize=12, fontweight="bold",
                color=TEXT if j == 0 else TEXT2)
    ax.text(x_v + 0.15, -0.35, "Back to normal", ha="left", va="center", fontsize=12, fontweight="bold")
    ax.plot([0, 12], [-0.02, -0.02], color=TEXT, lw=1.2)

    for i, (lab, name) in enumerate(LABELS):
        g = t[t["label"] == lab]
        heat = lab.startswith("폭염")
        y = i + 0.5
        ev = g[g["window"] == "event"].iloc[0]
        ax.text(x_lab, y - 0.13, name, ha="left", va="center", fontsize=13, fontweight="bold",
                color=TEXT2 if heat else TEXT)
        ax.text(x_lab, y + 0.2, f"n = {int(ev['n'])} · {int(ev['n_days'])} alert days", ha="left", va="center",
                fontsize=9.5, color=TEXT2)
        for j, (win, _) in enumerate(WINDOWS):
            r = g[g["window"] == win].iloc[0]
            bg, fg, wt = cell_style(r)
            cx = x0 + cw * j
            ax.add_patch(plt.Rectangle((cx + 0.06, i + 0.07), cw - 0.12, 0.86, facecolor=bg, edgecolor="none"))
            ax.text(cx + cw / 2, y - 0.1, pct(r["mean"]), ha="center", va="center", fontsize=15, color=fg,
                    fontweight=wt)
            ax.text(cx + cw / 2, y + 0.24, f"[{pct(r['lo'])}, {pct(r['hi'])}]", ha="center", va="center",
                    fontsize=8.5, color=fg if fg != TEXT3 else TEXT3, alpha=0.9)
        v, sub = verdict(g)
        ax.text(x_v + 0.15, y - 0.12, v, ha="left", va="center", fontsize=14, fontweight="bold",
                color=TEXT2 if heat else TEXT)
        ax.text(x_v + 0.15, y + 0.22, sub, ha="left", va="center", fontsize=9.5, color=TEXT2)
        if i == 1:
            ax.plot([0, 12], [i + 1, i + 1], color=LINE, lw=1.0)

    fig.text(0.0, 0.0, "Mean over station-events of Σ(actual − baseline) / Σ baseline; [95% CI] resamples alert days. "
             "Day 1 / Day 2 = first / second service day (19 hourly bins) after the alert ends.\n"
             "Train + 2024 events; excludes events followed by another alert within 48 h and events cut at the "
             "7-day cap. Heavy rain warning (5 alert days) not shown.\n"
             "Heatwave advisory, day 2 (−2.0%): the advisory itself barely moves ridership, so this later dip is "
             "not a recovery pattern (hot weather often continues after the advisory is lifted).",
             fontsize=9, color=TEXT2, ha="left", va="top", linespacing=1.5)
    out = FIG / "fig20_recovery_table_en.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


# ---------------------------------------------------------------- 그림
def fig21(t: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(10, 6.2))
    fig.subplots_adjust(left=0.09, right=0.80, top=0.80, bottom=0.14)
    fig.text(0.0, 0.99, "Cold wave: back to normal the next day. Heavy rain: one day later",
             fontsize=17, fontweight="bold", ha="left", va="top")
    fig.text(0.0, 0.925, "Ridership vs. expected (no-alert TiDE baseline), all station types together, "
             "with 95% CI.", fontsize=12, color=TEXT2, ha="left", va="top")
    xs = np.arange(len(WINDOWS))
    dodge = {"한파 주의보급": -0.04, "호우 주의보급": 0.04}
    ax.axhline(0, color=TEXT, lw=1.2, zorder=1)
    ax.text(-0.27, 0.15, "normal day", ha="left", va="bottom", fontsize=10.5, color=TEXT2)
    for lab, name in LABELS[:2]:
        g = t[t["label"] == lab].set_index("window").loc[[w for w, _ in WINDOWS]]
        x = xs + dodge[lab]
        c = LINE_COLOR[lab]
        heat = lab.startswith("폭염")
        lw, ms, z = (1.6, 7, 2) if heat else (3, 10, 4)
        ax.vlines(x, g["lo"] * 100, g["hi"] * 100, color=c, lw=lw, alpha=0.5, zorder=z - 1)
        ax.plot(x, g["mean"] * 100, color=c, lw=lw, marker="o", markersize=ms, markeredgecolor="white",
                markeredgewidth=1.2, zorder=z)
        last = g.iloc[-1]["mean"] * 100
        ax.text(x[-1] + 0.12, last + {"폭염 경보급": 0.35, "폭염 주의보급": -0.45}.get(lab, 0), name,
                ha="left", va="center", fontsize=12 if not heat else 10.5,
                fontweight="bold" if not heat else "normal", color=c if not heat else "#a8874f")
    ax.set_xticks(xs, [n for _, n in WINDOWS], fontsize=12)
    ax.set_xlim(-0.3, 2.3)
    ax.set_ylim(-8, 4)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%".replace("-", "−") if v else "0")
    ax.tick_params(length=0, labelsize=11)
    ax.grid(axis="y", color=LINE, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for s in ["top", "right", "left", "bottom"]:
        ax.spines[s].set_visible(False)
    ax.axvspan(-0.3, 0.5, color="#f5f5f5", zorder=0, lw=0)
    fig.text(0.0, 0.035, "Same numbers as the recovery table. Heatwaves are left out: no clear dip during the alert, so nothing to "
             "recover from. Train + 2024 events.", fontsize=9, color=TEXT2, ha="left", va="top")
    out = FIG / "fig21_recovery_path_en.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def main():
    t = compute()
    for f in (fig20(t), fig21(t)):
        print("saved", f.relative_to(ROOT))


if __name__ == "__main__":
    main()
