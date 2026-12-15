"""TiDE 결과를 발표용 영어 표 그림(PNG)으로 만든다. 모델·GPU 필요 없음 (results/tide/의 CSV만 읽음).

  python scripts/tide_presentation_tables.py

출력 (figures/tide/)
  table01_event_vs_normal_en.png   fig09 요약표: 유형별 A 충격 판정 배수 / B 평균 변화 95% CI / C 확실히 줄어든 비율 / 판정
  table02_timeofday_weekday_en.png fig12 평일: 특보 종류 x 역 유형 x 시간대, CI가 0을 포함하지 않는 칸만 색칠
  table03_timeofday_weekend_en.png fig12 주말·공휴일 (부록용)
"""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "tide"
FIG = ROOT / "figures" / "tide"

TEXT, TEXT2, LINE = "#191919", "#666666", "#d9d9d9"
DEC, INC = "#ec4647", "#257de0"          # 감소(빨강) / 증가(파랑), 0 = 흰색
HEADER_BG = "#f2f2f2"

LABELS = ["폭염 주의보급", "폭염 경보급", "한파 주의보급", "호우 주의보급", "호우 경보급"]
LABEL_EN = {"폭염 주의보급": "Heatwave advisory", "폭염 경보급": "Heatwave warning",
            "한파 주의보급": "Cold wave advisory", "호우 주의보급": "Heavy rain advisory",
            "호우 경보급": "Heavy rain warning"}
KIND_EN = {"폭염": "Heatwave", "한파": "Cold wave", "호우": "Heavy rain"}
GROUP_EN = {"Employment": "Business", "Commercial & Leisure": "Commercial & leisure",
            "Mixed": "Mixed", "Residential": "Residential"}
PERIOD_EN = {"새벽(~07시)": "Early\n(~07h)", "출근(07~09시)": "AM commute\n(07–09h)",
             "낮(09~18시)": "Daytime\n(09–18h)", "퇴근(18~20시)": "PM commute\n(18–20h)",
             "저녁(20~24시)": "Evening\n(20–24h)"}

plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "savefig.dpi": 200, "savefig.bbox": "tight"})


def mix(color, t):
    """white(t=0) -> color(t=1)"""
    c = np.array(to_rgb(color))
    return tuple(1 - t * (1 - c))


def cell(ax, x, y, w, h, text="", bg="white", color=TEXT, size=11, weight="normal", ha="center", pad=0.012):
    ax.add_patch(plt.Rectangle((x, y), w, h, facecolor=bg, edgecolor="white", lw=2))
    tx = x + w / 2 if ha == "center" else x + pad
    ax.text(tx, y + h / 2, text, ha=ha, va="center", fontsize=size, color=color, fontweight=weight,
            linespacing=1.15)


def hline(ax, y, x0=0, x1=1, lw=1, color=LINE):
    ax.plot([x0, x1], [y, y], color=color, lw=lw, solid_capstyle="butt")


# ------------------------------------------------------------------ table 1: fig09 요약
def table_event_vs_normal():
    bt = pd.read_csv(RES / "event_summary_by_type.csv").set_index("label").reindex(LABELS)
    ev, nm = bt["shock_rate_matched"] * 100, bt["match_false_shock_mean"] * 100
    ratio = ev / nm
    m, lo, hi = bt["cum_pct_mean"] * 100, bt["cum_pct_ci_lo"] * 100, bt["cum_pct_ci_hi"] * 100
    sd = bt["sig_decrease_rate"] * 100
    ci_ok = hi < 0

    def verdict(l):
        if bt.loc[l, "n_unique_origin_days"] < 10:
            return "Inconclusive\n(only %d days)" % bt.loc[l, "n_unique_origin_days"], TEXT2
        if ci_ok[l] and sd[l] >= 15 and ratio[l] >= 2:
            return "Clear drop", TEXT
        if ratio[l] >= 1.5:
            return "Weak: dips in some hours,\nshifted to other hours", TEXT2
        return "No clear signal", TEXT2

    cols = [("Event type\n(station-events, days)", 0.215),
            ("A. Flagged as 'shock'\nevents vs normal days", 0.20),
            ("B. Avg ridership change\n[95% CI]", 0.20),
            ("C. Clear drops\n(chance level = 5%)", 0.165),
            ("Verdict", 0.22)]
    row_h, head_h = 0.13, 0.15
    fig, ax = plt.subplots(figsize=(13, 5.2))
    ax.set_xlim(0, 1); ax.set_ylim(0, head_h + row_h * len(LABELS)); ax.invert_yaxis(); ax.axis("off")

    x = 0
    for name, w in cols:
        cell(ax, x, 0, w, head_h, name, bg=HEADER_BG, size=10.5, weight="bold",
             ha="left" if x == 0 else "center")
        x += w

    for i, l in enumerate(LABELS):
        y = head_h + i * row_h
        xs = np.cumsum([0] + [w for _, w in cols])
        n, d = int(bt.loc[l, "n_station_events"]), int(bt.loc[l, "n_unique_origin_days"])
        cell(ax, xs[0], y, cols[0][1], row_h, f"{LABEL_EN[l]}\n", size=11.5, weight="bold", ha="left")
        ax.text(xs[0] + 0.012, y + row_h * 0.70, f"n = {n}, {d} days", fontsize=9.5, color=TEXT2, va="center")

        strong = ratio[l] >= 2
        cell(ax, xs[1], y, cols[1][1], row_h, f"{ev[l]:.0f}% vs {nm[l]:.0f}%   ×{ratio[l]:.1f}",
             bg=mix(INC, 0.16) if strong else "white", size=11.5, weight="bold" if strong else "normal",
             color=TEXT if strong else TEXT2)
        cell(ax, xs[2], y, cols[2][1], row_h, f"{m[l]:+.1f}%  [{lo[l]:+.1f}, {hi[l]:+.1f}]",
             bg=mix(INC, 0.16) if ci_ok[l] else "white", size=11.5, weight="bold" if ci_ok[l] else "normal",
             color=TEXT if ci_ok[l] else TEXT2)
        big = sd[l] >= 15
        cell(ax, xs[3], y, cols[3][1], row_h, f"{sd[l]:.0f}%   (×{sd[l] / 5:.1f})",
             bg=mix(INC, 0.16) if big else "white", size=11.5, weight="bold" if big else "normal",
             color=TEXT if big else TEXT2)
        vt, vc = verdict(l)
        cell(ax, xs[4], y, cols[4][1], row_h, vt, size=10.5 if "\n" in vt else 11.5,
             weight="bold" if vt == "Clear drop" else "normal", color=vc, ha="left")
        hline(ax, y + row_h)
    hline(ax, head_h, lw=1.5, color=TEXT2)

    ax.set_title("Only cold waves and heavy-rain advisories pass all three checks against matched normal days",
                 loc="left", fontsize=13, color=TEXT, pad=12)
    fig.text(0.125, 0.05,
             "Shaded = passes the check (A: ×2 or more; B: 95% CI excludes 0; C: 15% or more).  "
             "Matched normal days: same station or station type, ±30 days of year, same length.\n"
             "A: 'shock' = actual below the 95% prediction interval for 2 consecutive time bins.  "
             "B: (actual − baseline) / baseline over the event; cluster bootstrap CI by start date.\n"
             "C: event's change below the 5th percentile of its own matched normal days (expected 5% if no effect).",
             fontsize=8.5, color=TEXT2, va="top")
    out = FIG / "table01_event_vs_normal_en.png"
    fig.savefig(out); plt.close(fig)
    return out


# ------------------------------------------------------------------ table 2/3: fig12 시간대 x 역 유형
def table_timeofday(daytype, out_name, title):
    d = pd.read_csv(RES / "timeofday_by_group.csv")
    d = d[d["daytype"] == daytype]
    kinds = [k for k in ["폭염", "한파", "호우"] if k in set(d["kind"])]
    groups = list(GROUP_EN)
    periods = list(PERIOD_EN)
    cap = 8.0                                   # 색 진하기 상한 (%)

    lab_w = 0.20
    col_w = (1 - lab_w) / len(periods)
    head_h, kind_h, row_h = 0.11, 0.075, 0.062
    total_h = head_h + len(kinds) * (kind_h + row_h * len(groups))
    fig, ax = plt.subplots(figsize=(12, 1.2 + 9.5 * total_h))
    ax.set_xlim(0, 1); ax.set_ylim(0, total_h); ax.invert_yaxis(); ax.axis("off")

    cell(ax, 0, 0, lab_w, head_h, "Station type", bg=HEADER_BG, size=10.5, weight="bold", ha="left")
    for j, p in enumerate(periods):
        cell(ax, lab_w + j * col_w, 0, col_w, head_h, PERIOD_EN[p], bg=HEADER_BG, size=10.5, weight="bold")
    hline(ax, head_h, lw=1.5, color=TEXT2)

    y = head_h
    for k in kinds:
        dk = d[d["kind"] == k]
        n_ev, n_days = int(dk["n_events"].max()), int(dk["n_days"].max())
        ax.text(0.005, y + kind_h * 0.6, f"{KIND_EN[k]}", fontsize=12, fontweight="bold", color=TEXT, va="center")
        ax.text(0.005 + 0.012 * len(KIND_EN[k]) + 0.02, y + kind_h * 0.6, f"up to {n_ev} station-events, {n_days} days",
                fontsize=9, color=TEXT2, va="center")
        y += kind_h
        for g in groups:
            cell(ax, 0, y, lab_w, row_h, GROUP_EN[g], size=11, ha="left")
            for j, p in enumerate(periods):
                r = dk[(dk["group"] == g) & (dk["period"] == p)]
                if r.empty:
                    cell(ax, lab_w + j * col_w, y, col_w, row_h, "–", color=TEXT2)
                    continue
                v, lo, hi = (r[c].iloc[0] * 100 for c in ["pct", "ci_lo", "ci_hi"])
                sig = lo > 0 or hi < 0
                if sig:
                    t = 0.15 + 0.75 * min(abs(v), cap) / cap
                    bg = mix(DEC if v < 0 else INC, t)
                    fc = "white" if t > 0.62 else TEXT
                    cell(ax, lab_w + j * col_w, y, col_w, row_h, f"{v:+.1f}%", bg=bg, color=fc, size=11.5,
                         weight="bold")
                else:
                    cell(ax, lab_w + j * col_w, y, col_w, row_h, f"{v:+.1f}%", color="#a6a6a6", size=11)
            hline(ax, y + row_h)
            y += row_h

    ax.set_title(title, loc="left", fontsize=13, color=TEXT, pad=12)
    fig.text(0.125, 0.06 - 0.02 * (daytype != "평일"),
             "Cell = (actual − baseline) / baseline summed over event hours in that time block.  "
             "Coloured = 95% CI excludes 0 (red: fewer riders, blue: more; darker = larger, capped at ±8%).\n"
             "Grey text = 95% CI includes 0 (not distinguishable from zero).  "
             "CI: cluster bootstrap by event start date.  Heatwave/heavy rain combine advisory- and warning-level events.",
             fontsize=8.5, color=TEXT2, va="top")
    out = FIG / out_name
    fig.savefig(out); plt.close(fig)
    return out


if __name__ == "__main__":
    print(table_event_vs_normal())
    print(table_timeofday("평일", "table02_timeofday_weekday_en.png",
                          "Weekdays: commute hours barely drop; cold and rain cut daytime and evening trips"))
    print(table_timeofday("주말·공휴일", "table03_timeofday_weekend_en.png",
                          "Weekends & holidays (appendix): wide intervals, fewer event days"))
