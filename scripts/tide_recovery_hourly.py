"""특보 종료 전후를 시간대(≈1시간) 단위로 보는 발표용 그림 (영어). TiDE 결과만 읽는다.

  python scripts/tide_recovery_hourly.py

이벤트는 tide_recovery_by_group.load()와 같은 '깨끗한' 이벤트만 쓴다
(종료 후 48시간 안에 같은 역에서 다른 특보가 시작했거나 7일 상한에 걸린 이벤트 제외).

출력 (figures/tide/, results/tide/)
  fig14_rain_recovery_hourly_en.png   호우 주의보: 종료 전 6시간 ~ 종료 후 24시간, 경과 시간 기준
                                      (왼쪽 = 역 유형별, 오른쪽 = 종료 시각대별: 새벽·낮·저녁)
  fig15_nextday_by_hour_en.png        한파 주의보·폭염 경보: 특보 마지막 날 vs 다음 날, 시각 기준, 역 유형별
  recovery_hourly.csv                 두 그림의 숫자

값 = Σ(실제−기준선) / Σ기준선 (그 시점의 이벤트를 모두 더한 뒤 나눔. 승객 적은 새벽의 %가 튀지 않게).
95% CI = 같은 날 시작한 이벤트를 한 묶음으로 리샘플링한 cluster bootstrap.

시각: 하루 19개 시간대. before_06(0~6시, 실제 승객은 대부분 5시 반 이후)는 5시로, h23_24(after_24 포함)는 23시로 본다.
호우는 특보가 시간 단위라 종료 시각이 제각각이다. 회복 첫 시간대가 '종료 시각'과 같은 시각에서 시작한다
(예: end 11:00 -> h11_12부터 회복 구간). 그래서 경과 시간 = 시간대 시각 − 종료 시각.
폭염·한파는 일 단위라 늘 자정에 끝나므로 '종료 후 n시간'이 곧 '다음 날 n시'다 -> 시각 기준으로 따로 그린다.
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tide_recovery_by_group as rg  # noqa: E402

ROOT, RES, FIG = rg.ROOT, rg.RES, rg.FIG
TEXT, TEXT2, TEXT3, LINE, BAND = rg.TEXT, rg.TEXT2, rg.TEXT3, rg.LINE, rg.BAND
GROUPS, GROUP_EN, GCOL, GMARK = rg.GROUPS, rg.GROUP_EN, rg.GCOL, rg.GMARK
NB, BOOT_ITER, SEED = rg.NB, rg.BOOT_ITER, rg.SEED
POOLED = "#4a4a4a"
LAST_DAY = "#b3b3b3"

RAIN = "호우 주의보급"
NEXTDAY = ["한파 주의보급", "폭염 경보급"]
X_RAIN = np.arange(-6, 25)                      # 종료 전 6시간 ~ 종료 후 24시간
END_SLOTS = [("night", "Ended 00–06 h", (0, 6)), ("day", "Ended 07–16 h", (7, 16)),
             ("evening", "Ended 17–23 h", (17, 23))]
COMMUTE = [(7, 9), (18, 20)]

plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "savefig.dpi": 200, "savefig.bbox": "tight",
                     "axes.edgecolor": LINE, "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT})


def bin_hour(tb: pd.Series) -> np.ndarray:
    h = tb.str.slice(1, 3)
    return np.where(tb == "before_06", 5, pd.to_numeric(h, errors="coerce")).astype(int)


def load():
    em, _ = rg.load()   # 깨끗한 주 분석 이벤트
    em = em[em["label"].isin([RAIN] + NEXTDAY)].copy()
    pr = pd.read_csv(RES / "tide_event_predictions.csv.gz", encoding="utf-8-sig",
                     usecols=["event_id", "date", "time_bin", "step", "y", "yhat"])
    pr = pr[pr["event_id"].isin(em["event_id"])].copy()
    pr["clock"] = pd.to_datetime(pr["date"]) + pd.to_timedelta(bin_hour(pr["time_bin"]), unit="h")
    pr["hour"] = bin_hour(pr["time_bin"])
    pr["gap"] = pr["y"] - pr["yhat"]
    keep = ["event_id", "label", "group", "origin_date", "end", "event_steps_used"]
    return pr.merge(em[keep], on="event_id"), em


def ratio_ci(d: pd.DataFrame, keys: list[str], xcol: str, rng) -> pd.DataFrame:
    """keys x xcol마다 Σgap/Σyhat 와 날짜 묶음 bootstrap 95% CI."""
    rows = []
    for k, g in d.groupby(keys):
        k = k if isinstance(k, tuple) else (k,)
        G = g.pivot_table(index="origin_date", columns=xcol, values="gap", aggfunc="sum", fill_value=0)
        Y = g.pivot_table(index="origin_date", columns=xcol, values="yhat", aggfunc="sum", fill_value=0)
        N = g.pivot_table(index="origin_date", columns=xcol, values="event_id", aggfunc="nunique", fill_value=0)
        Gv, Yv = G.to_numpy(), Y.to_numpy()
        D = len(G)
        pick = rng.integers(0, D, (BOOT_ITER, D))
        bs = Gv[pick].sum(axis=1) / np.maximum(Yv[pick].sum(axis=1), 1)
        lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
        for j, x in enumerate(G.columns):
            rows.append(dict(zip(keys, k), **{xcol: x, "pct": Gv[:, j].sum() / max(Yv[:, j].sum(), 1),
                                              "lo": lo[j], "hi": hi[j], "n_events": int(N.iloc[:, j].sum()),
                                              "n_days": int((N.iloc[:, j] > 0).sum())}))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 계산
def rain_table(pr: pd.DataFrame, rng) -> pd.DataFrame:
    d = pr[pr["label"] == RAIN].copy()
    d["elapsed"] = ((d["clock"] - pd.to_datetime(d["end"])) / pd.Timedelta(hours=1)).round().astype(int)
    d = d[d["elapsed"].between(X_RAIN.min(), X_RAIN.max())]
    end_h = pd.to_datetime(d["end"]).dt.hour
    d["end_slot"] = "other"
    for key, _, (a, b) in END_SLOTS:
        d.loc[end_h.between(a, b), "end_slot"] = key
    by_g = ratio_ci(d, ["group"], "elapsed", rng).assign(view="by_group")
    by_e = ratio_ci(d, ["end_slot"], "elapsed", rng).assign(view="by_end_time")
    n_slot = d.groupby("end_slot")["event_id"].nunique()
    n_grp = d.groupby("group")["event_id"].nunique()
    return pd.concat([by_g, by_e], ignore_index=True), n_slot, n_grp


def nextday_table(pr: pd.DataFrame, rng) -> pd.DataFrame:
    d = pr[pr["label"].isin(NEXTDAY)].copy()
    rel = d["step"] - d["event_steps_used"]
    d["day"] = np.select([rel.between(-NB, -1), rel.between(0, NB - 1)], ["last", "next"], "other")
    d = d[d["day"] != "other"]
    return ratio_ci(d, ["label", "group", "day"], "hour", rng)


# ---------------------------------------------------------------- 그림
def style(ax, ylim):
    ax.axhline(0, color=TEXT2, lw=1, zorder=1)
    ax.grid(axis="y", color=LINE, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, labelsize=9.5)
    ax.set_ylim(*ylim)


def pct_fmt(ax):
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%".replace("-", "−") if round(v) else "0")


def line_ci(ax, x, m, lo, hi, color, lw=2, marker=None, z=3, label=None):
    ax.fill_between(x, lo, hi, color=color, alpha=0.13, lw=0, zorder=z - 1)
    ax.plot(x, m, color=color, lw=lw, zorder=z, marker=marker, markersize=4.5, markeredgecolor="white",
            markeredgewidth=0.6, label=label)


def fig_rain(t: pd.DataFrame, n_slot, n_grp):
    fig = plt.figure(figsize=(16, 6.4))
    gs = fig.add_gridspec(1, 4, width_ratios=[2.2, 1, 1, 1], wspace=0.12, left=0.045, right=0.995,
                          top=0.80, bottom=0.2)
    axL = fig.add_subplot(gs[0])
    axR = [fig.add_subplot(gs[i], sharey=axL) for i in (1, 2, 3)]
    fig.text(0.0, 0.985, "Heavy-rain advisory: how ridership comes back, hour by hour after the rain alert ends",
             fontsize=16, fontweight="bold", ha="left", va="top")
    fig.text(0.0, 0.93, "Change vs. TiDE baseline, Σ(actual − baseline) / Σ baseline over all events at that hour, "
             "with 95% cluster-bootstrap band. Train + 2024 events with a clean 48 h after-window.",
             fontsize=10.5, color=TEXT2, ha="left", va="top")

    sub = t[t["view"] == "by_group"]
    vals = t[["lo", "hi"]].to_numpy() * 100
    ylim = (2 * np.floor(np.nanpercentile(vals, 1) / 2) - 1, 2 * np.ceil(np.nanpercentile(vals, 99) / 2) + 1)
    for gname in GROUPS:
        g = sub[sub["group"] == gname].sort_values("elapsed")
        line_ci(axL, g["elapsed"], g["pct"] * 100, g["lo"] * 100, g["hi"] * 100, GCOL[gname],
                marker=GMARK[gname], label=f"{GROUP_EN[gname]} (n={n_grp.get(gname, 0)})")
    axL.set_title("By station type", fontsize=12, fontweight="bold", loc="left", pad=22)
    axL.text(0, 1.015, "all end times", transform=axL.transAxes, fontsize=9, color=TEXT2, ha="left", va="bottom")
    axL.legend(loc="lower right", frameon=False, fontsize=9.5, handlelength=1.6)

    ev = t[t["view"] == "by_end_time"]
    for ax, (key, title, _) in zip(axR, END_SLOTS):
        g = ev[ev["end_slot"] == key].sort_values("elapsed")
        line_ci(ax, g["elapsed"], g["pct"] * 100, g["lo"] * 100, g["hi"] * 100, POOLED, lw=1.8)
        ax.set_title(f"{title}", fontsize=11.5, fontweight="bold", loc="left", pad=22)
        ax.text(0, 1.015, f"all station types · n={n_slot.get(key, 0)}", transform=ax.transAxes, fontsize=9,
                color=TEXT2, ha="left", va="bottom")
        plt.setp(ax.get_yticklabels(), visible=False)

    for ax in [axL] + axR:
        style(ax, ylim)
        ax.axvspan(X_RAIN.min() - 0.5, -0.5, color=BAND, zorder=0, lw=0)
        ax.axvline(-0.5, color=TEXT3, lw=0.8, ls=(0, (3, 2)), zorder=1)
        ax.set_xlim(X_RAIN.min() - 0.5, X_RAIN.max() + 0.5)
        ax.set_xticks([-6, 0, 6, 12, 18, 24])
        ax.text(-0.5, ylim[0], " alert ends", fontsize=8.5, color=TEXT2, ha="left", va="bottom")
    pct_fmt(axL)
    axL.set_xlabel("Hours from the end of the alert (negative = earlier the same day)", fontsize=10,
                   color=TEXT2)
    axR[1].set_xlabel("Hours from the end of the alert", fontsize=10, color=TEXT2)

    fig.text(0.0, 0.065,
             "Hour 0 = first hourly bin after the alert ends; negative hours are the alert-day hours before it (for short alerts this includes hours before the rain began). Bins run 05–24 h (the 00–06 bin is drawn at 05 h); "
             "no trains run 01–05 h, so an alert ending at night jumps straight to the morning.\n"
             "Right panels pool all station types because each type has too few events per end-time slot. "
             "Within one panel, 'hours after' is close to a clock time, so commute patterns show through.\n"
             "Heavy-rain warning (5 alert days) is left out: too few events for an hourly view.",
             fontsize=8.8, color=TEXT2, ha="left", va="top", linespacing=1.5)
    out = FIG / "fig14_rain_recovery_hourly_en.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def fig_nextday(t: pd.DataFrame, em: pd.DataFrame):
    fig, axes = plt.subplots(len(NEXTDAY), len(GROUPS), figsize=(16, 7.6), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.06, right=0.995, top=0.8, bottom=0.14, wspace=0.07, hspace=0.38)
    fig.text(0.0, 0.985, "Cold wave and heat: which hours stay low on the day after the alert",
             fontsize=16, fontweight="bold", ha="left", va="top")
    fig.text(0.0, 0.94, "These alerts are daily, so they always end at midnight and 'hours after' = clock time of the "
             "next day. Grey = last alert day, colour = day after. Σ(actual − baseline) / Σ baseline, 95% band.",
             fontsize=10.5, color=TEXT2, ha="left", va="top")
    vals = t[["lo", "hi"]].to_numpy() * 100
    ylim = (2 * np.floor(np.nanpercentile(vals, 1) / 2) - 1, 2 * np.ceil(np.nanpercentile(vals, 99) / 2) + 1)
    hours = np.arange(5, 24)
    for i, lab in enumerate(NEXTDAY):
        for j, gname in enumerate(GROUPS):
            ax = axes[i, j]
            for a, b in COMMUTE:
                ax.axvspan(a - 0.5, b - 0.5, color=BAND, zorder=0, lw=0)
            for day, col, lw in (("last", LAST_DAY, 1.6), ("next", GCOL[gname], 2.2)):
                g = t[(t["label"] == lab) & (t["group"] == gname) & (t["day"] == day)].sort_values("hour")
                line_ci(ax, g["hour"], g["pct"] * 100, g["lo"] * 100, g["hi"] * 100, col, lw=lw,
                        z=3 if day == "next" else 2)
            n = int(((em["label"] == lab) & (em["group"] == gname)).sum())
            thin = n < 20
            style(ax, ylim)
            if i == 0:
                ax.set_title(GROUP_EN[gname], fontsize=12, fontweight="bold", loc="left", pad=20)
            ax.text(0, 1.02, f"n = {n}" + ("  (few events: noisy)" if thin else ""), transform=ax.transAxes,
                    fontsize=9, color=TEXT3 if thin else TEXT2, ha="left", va="bottom")
            ax.set_xticks([6, 9, 12, 15, 18, 21, 24 - 1], ["06", "09", "12", "15", "18", "21", "23"])
            ax.set_xlim(4.5, 23.5)
        axes[i, 0].set_ylabel(rg.LABEL_EN[lab], fontsize=11.5, fontweight="bold", color=TEXT, labelpad=10)
        pct_fmt(axes[i, 0])
    for ax in axes[-1]:
        ax.set_xlabel("Hour of day", fontsize=10, color=TEXT2)
    handles = [Line2D([], [], color=LAST_DAY, lw=1.6, label="Last alert day"),
               Line2D([], [], color=TEXT2, lw=2.2, label="Day after (station-type colour)"),
               plt.Rectangle((0, 0), 1, 1, color=BAND, label="Commute hours 07–09, 18–20")]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(0.0, 0.905), ncol=3, frameon=False,
               fontsize=10, handletextpad=0.5, columnspacing=1.8)
    fig.text(0.0, 0.035,
             "05 h = the 00–06 bin (mostly first trains). Clean events only: no other alert within 48 h after the end, "
             "not cut at the 7-day cap (this keeps 94% of cold-wave but only 34% of heatwave-warning events).",
             fontsize=8.8, color=TEXT2, ha="left", va="top", linespacing=1.5)
    out = FIG / "fig15_nextday_by_hour_en.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def main():
    rng = np.random.default_rng(SEED)
    pr, em = load()
    rt, n_slot, n_grp = rain_table(pr, rng)
    nt = nextday_table(pr, rng)
    pd.concat([rt.assign(figure="fig14"), nt.assign(figure="fig15")], ignore_index=True).to_csv(
        RES / "recovery_hourly.csv", index=False, encoding="utf-8-sig")
    for f in (fig_rain(rt, n_slot, n_grp), fig_nextday(nt, em)):
        print("saved", f.relative_to(ROOT))


if __name__ == "__main__":
    main()
