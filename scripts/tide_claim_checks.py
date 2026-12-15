"""발표 주장 두 가지를 TiDE 결과로 확인하는 그림 (영어). GPU 필요 없음.

  python scripts/tide_claim_checks.py

fig22_rain_nextday_rainfall_en.png
  주장 '호우는 회복이 느리다 (침수 정비 때문?)' 점검.
  호우 주의보 깨끗한 이벤트(fig17·20과 같음)의 '종료 후 1일' 변화를
    (A) 그 역 AWS의 종료 후 1일(19개 시간대) 강수량: 1 mm 미만(마름) vs 이상(비가 계속)
    (B) 특보 기간 강수량 3분위 (폭우일수록 오래 가는가)
  로 나눈다. 침수 기록은 자료에 없어 침수 자체는 확인할 수 없다.
fig23_weekday_weekend_en.png
  주장 '평일 출퇴근 시간은 덜 줄고 주말·공휴일은 더 준다' 점검.
  특보 기간 Σ(실제−기준선)/Σ기준선, 특보 종류(주의보+경보) x 평일/주말·공휴일 x 시간대 묶음, 역 유형 합침.
  table02·03(역 유형별)과 같은 이벤트·시간대 정의 (tide_station_analysis).
출력 숫자: results/tide/claim_checks.csv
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
import tide_station_analysis as tsa  # noqa: E402

ROOT, RES, FIG = rg.ROOT, rg.RES, rg.FIG
TEXT, TEXT2, TEXT3, LINE = "#191919", "#666666", "#9a9a9a", "#d9d9d9"
RAIN = "호우 주의보급"
WEEKDAY_C, OFF_C = "#2f6fd0", "#e8743b"
KIND_EN = {"폭염": "Heatwave", "한파": "Cold wave", "호우": "Heavy rain"}
PERIOD_EN = {"새벽(~07시)": "Early\n~07h", "출근(07~09시)": "AM\ncommute", "낮(09~18시)": "Daytime\n09–18h",
             "퇴근(18~20시)": "PM\ncommute", "저녁(20~24시)": "Evening\n20–24h"}
MI = ROOT / "data" / "processed" / "model_input_53_hourly.csv.gz"

plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "savefig.dpi": 200, "savefig.bbox": "tight",
                     "text.color": TEXT, "axes.edgecolor": LINE, "xtick.color": TEXT2, "ytick.color": TEXT2})


def pfmt(v):
    return f"{v:+.1f}%".replace("-", "−")


def style(ax):
    ax.axhline(0, color=TEXT, lw=1.1, zorder=1) if ax.name == "rectilinear" else None
    ax.grid(axis="y", color=LINE, lw=0.6, zorder=0)
    ax.set_axisbelow(True)
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.tick_params(length=0, labelsize=10.5)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0f}%".replace("-", "−") if v else "0")


# ---------------------------------------------------------------- 계산
def rain_table(rng) -> pd.DataFrame:
    em, pr = rg.load()
    em = em[em["label"] == RAIN]
    w = rg.window_pct(em, pr[pr["event_id"].isin(em["event_id"])])
    d1 = w[w["win"] == "rec1"].set_index("event_id")

    p = pd.read_csv(RES / "tide_event_predictions.csv.gz",
                    usecols=["event_id", "station", "date", "time_bin", "step"])
    p = p[p["event_id"].isin(em["event_id"])]
    p["rel"] = p["step"] - p["event_id"].map(em.set_index("event_id")["event_steps_used"])
    mi = pd.read_csv(MI, usecols=["station", "date", "time_bin", "rain_mm"])
    p = p.merge(mi, on=["station", "date", "time_bin"], how="left")
    d1["rain_event"] = p[p["rel"] < 0].groupby("event_id")["rain_mm"].sum()
    d1["rain_day1"] = p[p["rel"].between(0, rg.NB - 1)].groupby("event_id")["rain_mm"].sum()

    q1, q2 = d1["rain_event"].quantile([1 / 3, 2 / 3]).values
    splits = {
        "dry": d1["rain_day1"] < 1, "wet": d1["rain_day1"] >= 1,
        "light": d1["rain_event"] <= q1, "mid": d1["rain_event"].between(q1, q2, inclusive="right"),
        "heavy": d1["rain_event"] > q2,
    }
    rows = []
    for key, m in splits.items():
        s = d1[m].reset_index()
        lo, hi = rg.cluster_ci(s, rng)
        rows.append(dict(check="rain_day1", key=key, n=len(s), n_days=s["origin_date"].nunique(),
                         pct=s["pct"].mean(), lo=lo, hi=hi, rain_event_median=s["rain_event"].median(),
                         rain_day1_median=s["rain_day1"].median()))
    return pd.DataFrame(rows)


def daytype_table(rng) -> pd.DataFrame:
    em, _, _, hol = tsa.load_inputs(RES)
    pr = pd.read_csv(RES / "tide_event_predictions.csv.gz",
                     usecols=["event_id", "date", "time_bin", "phase", "y", "yhat"])
    pr = pr[pr["phase"] == "event"].merge(em[["event_id", "kind", "origin_date"]], on="event_id")
    pr["date"] = pd.to_datetime(pr["date"])
    off = (pr["date"].dt.dayofweek >= 5) | pr["date"].map(hol).fillna(0).astype(bool)
    pr["daytype"] = np.where(off, "off", "weekday")
    pr["period"] = pr["time_bin"].map(tsa.PERIOD_OF)
    pr["gap"] = pr["y"] - pr["yhat"]
    rows = []
    for (kind, dt, per), d in pr.dropna(subset=["period"]).groupby(["kind", "daytype", "period"]):
        lo, hi = tsa.cluster_boot_ratio(d, rg.BOOT_ITER, rng)
        rows.append(dict(check="daytype", kind=kind, key=dt, period=per, n=d["event_id"].nunique(),
                         n_days=d["date"].dt.date.nunique(), pct=d["gap"].sum() / d["yhat"].sum(), lo=lo, hi=hi))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- fig22
def fig22(t: pd.DataFrame):
    t = t.set_index("key")
    fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.8), gridspec_kw=dict(width_ratios=[2, 3]))
    fig.subplots_adjust(left=0.06, right=0.99, top=0.72, bottom=0.2, wspace=0.25)
    fig.text(0.0, 0.99, "Heavy rain: the next-day dip follows the rain that keeps falling, not the storm size",
             fontsize=16, fontweight="bold", ha="left", va="top")
    fig.text(0.0, 0.925, "Ridership on the first day after a heavy-rain advisory ends, vs. expected (TiDE baseline), "
             "with 95% CI.", fontsize=11.5, color=TEXT2, ha="left", va="top")

    panels = [
        (axes[0], "A. Did it still rain the next day?", "station's own rain gauge (AWS)",
         [("dry", "Dry\n(< 1 mm)", "#8fb3e0"), ("wet", "Still raining\n(≥ 1 mm)", "#0f6fb5")]),
        (axes[1], "B. Did a bigger storm leave a longer dip?", "rain during the alert, thirds",
         [("light", "Lightest third", "#9ccfc4"), ("mid", "Middle third", "#3fa894"), ("heavy", "Heaviest third",
                                                                                         "#0b6e5d")]),
    ]
    for ax, title, sub, keys in panels:
        for i, (k, lab, c) in enumerate(keys):
            r = t.loc[k]
            v, lo, hi = r["pct"] * 100, r["lo"] * 100, r["hi"] * 100
            sig = hi < 0
            ax.bar(i, v, width=0.6, color=c if sig else "#d6d6d6", zorder=2)
            ax.vlines(i, lo, hi, color=TEXT2, lw=1.4, zorder=3)
            ax.text(i, min(lo, v) - 0.35, pfmt(v), ha="center", va="top", fontsize=13, fontweight="bold",
                    color=TEXT if sig else TEXT3)
            extra = f"{r['rain_event_median']:.0f} mm" if k in ("light", "mid", "heavy") else \
                f"{r['rain_day1_median']:.1f} mm"
            keys_info = keys_info if i else []
            keys_info.append(f"\n{int(r['n'])} events · {int(r['n_days'])} days\nmedian {extra}")
        ax.set_xticks(range(len(keys)), [lab + info for (_, lab, _), info in zip(keys, keys_info)], fontsize=10.5)
        ax.set_ylim(-8.5, 1.5)
        ax.set_xlim(-0.6, len(keys) - 0.4)
        ax.axhline(0, color=TEXT, lw=1.1, zorder=1)
        style(ax)
        ax.set_title(title, fontsize=12.5, fontweight="bold", loc="left", pad=20)
        ax.text(0, 1.02, sub, transform=ax.transAxes, fontsize=9.5, color=TEXT2, ha="left", va="bottom")

    fig.text(0.0, 0.06, "Grey bar = 95% CI includes 0 (not different from a normal day). Clean heavy-rain advisory "
             "events, train + 2024 (n = 340, 27 alert days). Rain = sum of the station's nearest AWS gauge.\n"
             "Our data has no flooding or station-closure records, so flooding itself cannot be tested here; "
             "the pattern above is what flooding would need to explain.",
             fontsize=9, color=TEXT2, ha="left", va="top", linespacing=1.5)
    out = FIG / "fig22_rain_nextday_rainfall_en.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


# ---------------------------------------------------------------- fig23
def fig23(t: pd.DataFrame):
    kinds = ["한파", "호우", "폭염"]
    periods = list(tsa.PERIODS)
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.6), sharey=True)
    fig.subplots_adjust(left=0.05, right=0.995, top=0.72, bottom=0.2, wspace=0.08)
    fig.text(0.0, 0.99, "Weekdays: commute hours barely drop.  Weekends and holidays: bigger drops",
             fontsize=16, fontweight="bold", ha="left", va="top")
    fig.text(0.0, 0.925, "Ridership during the alert vs. expected (TiDE baseline), all station types together, "
             "with 95% CI.", fontsize=11.5, color=TEXT2, ha="left", va="top")
    xs = np.arange(len(periods))
    for ax, kind in zip(axes, kinds):
        k = t[t["kind"] == kind]
        for key, c, dx, name in (("weekday", WEEKDAY_C, -0.13, "Weekday"), ("off", OFF_C, 0.13, "Weekend / holiday")):
            g = k[k["key"] == key].set_index("period").reindex(periods)
            x = xs + dx
            ax.vlines(x, g["lo"] * 100, g["hi"] * 100, color=c, lw=2, alpha=0.45, zorder=2)
            ax.scatter(x, g["pct"] * 100, s=70, color=c, edgecolor="white", linewidth=1, zorder=3, label=name)
        for a in (1, 3):  # 출퇴근 칸 강조
            ax.axvspan(a - 0.45, a + 0.45, color="#f3f3f3", zorder=0, lw=0)
        ax.axhline(0, color=TEXT, lw=1.1, zorder=1)
        style(ax)
        ax.set_xticks(xs, [PERIOD_EN[p] for p in periods], fontsize=10)
        ax.set_xlim(-0.6, len(periods) - 0.4)
        ax.set_ylim(-20, 5)
        nd = k.groupby("key")["n_days"].max()
        ax.set_title(KIND_EN[kind], fontsize=13, fontweight="bold", loc="left", pad=20)
        ax.text(0, 1.02, f"alert days: {nd.get('weekday', 0)} weekday · {nd.get('off', 0)} weekend/holiday",
                transform=ax.transAxes, fontsize=9.5, color=TEXT2, ha="left", va="bottom")
    axes[0].legend(loc="lower left", frameon=False, fontsize=10.5, handletextpad=0.3)
    fig.text(0.0, 0.06, "Shaded = commute blocks (07–09h, 18–20h). On weekends these hours are not commute hours, "
             "so compare the pattern, not the label. Heat and heavy rain combine advisory- and warning-level "
             "events.\nΣ(actual − baseline) / Σ baseline over alert hours in each block; CI resamples alert start "
             "dates. Heavy rain has few weekend/holiday alert days, so its intervals are wide.",
             fontsize=9, color=TEXT2, ha="left", va="top", linespacing=1.5)
    out = FIG / "fig23_weekday_weekend_en.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def main():
    rng = np.random.default_rng(rg.SEED)
    rt = rain_table(rng)
    dt = daytype_table(rng)
    pd.concat([rt, dt], ignore_index=True).to_csv(RES / "claim_checks.csv", index=False, encoding="utf-8-sig")
    print(rt.round(4).to_string())
    print(dt.assign(pct=(dt.pct * 100).round(1)).pivot_table(index=["kind", "key"], columns="period",
                                                               values="pct").to_string())
    for f in (fig22(rt), fig23(dt)):
        print("saved", f.relative_to(ROOT))


if __name__ == "__main__":
    main()
