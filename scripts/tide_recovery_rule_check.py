"""회복 규칙(95% 구간 안 R개 시간대 연속)의 R을 데이터로 점검한다. TiDE 결과만 읽는다.

  python scripts/tide_recovery_rule_check.py [--placebo PATH]

현재 설정 R = 6 (tide_counterfactual.py recovery_consec_bins). R = 1..12를 바꿔가며 같은 규칙을 다시 적용한다.
회복 탐색은 원래 코드와 같다: 이벤트 끝 다음 시간대부터, inside(구간 아래도 위도 아님)가 R개 연속인 첫 시점.
관찰 기간은 주 분석 m = 2일(38개 시간대).

세 가지를 본다
  A. 정상일(placebo, train+2024): 가짜 이벤트 끝에서 같은 규칙을 적용. 효과가 없으니 '바로 회복(0시간)'이어야 정상.
     R이 길수록 우연히 구간을 벗어나는 시간대에 걸려 회복이 늦어지거나 못 찾는다 -> R의 상한.
  B. 회복 판정 뒤 재발: 회복 시점 이후 관찰 기간 안에 다시 충격(구간 아래 2개 연속)이 나오는 비율을
     이벤트와 정상일에서 비교. 이벤트가 정상일보다 높으면 성급한 회복 판정이 섞여 있다는 뜻 -> R의 하한.
  C. 결론의 민감도: 특보 유형별 '종료 때 이미 회복' 비율이 R에 따라 얼마나 바뀌나.
  (참고로 CSV의 table=gap은 충격 사이에 끼인 inside 연속 길이 분포. 정상일은 구간 아래 자체가 드물어 간격이 길게 나와
   이벤트와 직접 비교하기 어려워 그림에서는 뺐다.)
이벤트는 tide_recovery_by_group.load()의 깨끗한 이벤트(종료 후 48시간 안 다른 특보 없음, 7일 상한 아님)만 쓴다.

출력: results/tide/recovery_rule_check.csv, figures/tide/fig16_recovery_rule_check_en.png
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import tide_recovery_by_group as rg  # noqa: E402

ROOT, RES, FIG = rg.ROOT, rg.RES, rg.FIG
TEXT, TEXT2, TEXT3, LINE, BAND = rg.TEXT, rg.TEXT2, rg.TEXT3, rg.LINE, rg.BAND
NB = rg.NB
M_DAYS = 2
SHOCK_K = 2
RS = list(range(1, 13))
R_NOW = 6
DEFAULT_PLACEBO = ROOT / "drive_tide" / "run_20261208_0501" / "interim" / "tide" / "pred_placebo.parquet"
LABEL_COL = {"한파 주의보급": "#257de0", "호우 주의보급": "#00b894", "호우 경보급": "#6a4ce2",
             "폭염 경보급": "#ec4647", "폭염 주의보급": "#f47230"}

plt.rcParams.update({"font.family": ["Arial", "DejaVu Sans"], "savefig.dpi": 200, "savefig.bbox": "tight",
                     "axes.edgecolor": LINE, "xtick.color": TEXT2, "ytick.color": TEXT2, "text.color": TEXT})


# ---------------------------------------------------------------- 규칙
def runs(b: np.ndarray):
    """True 연속 구간들의 (시작, 길이)."""
    out, start = [], None
    for i, v in enumerate(b):
        if v and start is None:
            start = i
        elif not v and start is not None:
            out.append((start, i - start))
            start = None
    if start is not None:
        out.append((start, len(b) - start))
    return out


def first_shock(below: np.ndarray, start: int, k: int = SHOCK_K):
    cur = 0
    for i in range(start, len(below)):
        cur = cur + 1 if below[i] else 0
        if cur >= k:
            return i
    return None


def recovery(inside, below, clock, L, last, R):
    """원래 코드와 같은 회복 탐색 + 재발 여부."""
    r_found = None
    for r in range(L, last - R + 1):
        if inside[r: r + R].all():
            r_found = r
            break
    if r_found is None:
        return dict(censored=True, hours=np.nan, bins=np.nan, relapse=np.nan)
    hours = 0.0 if r_found == L else (clock[r_found] - clock[L - 1]) / np.timedelta64(1, "h")
    rel = first_shock(below[:last], r_found + R) is not None
    return dict(censored=False, hours=hours, bins=r_found - L, relapse=rel)


def window_arrays(g: pd.DataFrame):
    g = g.sort_values("step")
    y, lo, hi = g["y"].to_numpy(float), g["lo95"].to_numpy(float), g["hi95"].to_numpy(float)
    below, above = y < lo, y > hi
    return below, ~(below | above), g["clock"].to_numpy()


def clock_of(df: pd.DataFrame) -> pd.Series:
    """시간대가 끝나는 시각 (before_06=06시, h23_24=24시). tide_counterfactual.ds_to_clock과 같은 기준."""
    bins = ["before_06"] + [f"h{h:02d}_{h + 1:02d}" for h in range(6, 24)]
    idx = df["time_bin"].map({b: i for i, b in enumerate(bins)})
    return pd.to_datetime(df["date"]) + pd.to_timedelta(6 + idx, unit="h")


# ---------------------------------------------------------------- 계산
def eval_windows(pred: pd.DataFrame, meta: pd.DataFrame, id_col: str, kind: str) -> tuple[pd.DataFrame, list]:
    rows, gaps = [], []
    for wid, g in pred.groupby(id_col):
        mt = meta.loc[wid]
        L = int(mt["L"])
        below, inside, clock = window_arrays(g)
        last = min(len(below), L + M_DAYS * NB)
        if last - L < M_DAYS * NB:
            continue
        # B: 충격 사이에 끼인 inside 연속 (첫 below ~ 마지막 below 사이, 관찰 기간 끝까지)
        bl = np.where(below[:last])[0]
        if len(bl) >= 2:
            seg_inside = inside[bl[0]: bl[-1] + 1]
            gaps += [(kind, mt.get("label", "placebo"), n) for s, n in runs(seg_inside)]
        for R in RS:
            rows.append(dict(kind=kind, wid=wid, label=mt.get("label", "placebo"), R=R,
                             **recovery(inside, below, clock, L, last, R)))
    return pd.DataFrame(rows), gaps


def load_events():
    em, _ = rg.load()
    em = em[em["shock_detected"].astype(bool)].copy()
    pr = pd.read_csv(RES / "tide_event_predictions.csv.gz", encoding="utf-8-sig",
                     usecols=["event_id", "date", "time_bin", "step", "y", "lo95", "hi95"])
    pr = pr[pr["event_id"].isin(em["event_id"])].copy()
    pr["clock"] = clock_of(pr)
    meta = em.set_index("event_id")[["label", "event_steps_used"]].rename(columns={"event_steps_used": "L"})
    return pr, meta


def load_placebo(path: Path):
    pp = pd.read_parquet(path, columns=["wid", "step", "y", "lo95", "hi95", "L", "date", "time_bin"])
    pl = pd.read_csv(RES / "placebo_list.csv", encoding="utf-8-sig")
    keep = pl.loc[pl["split"].isin(["train", "validation"]), "placebo_id"]
    pp = pp[pp["wid"].isin(keep)].copy()
    pp["clock"] = clock_of(pp)
    meta = pp.groupby("wid")["L"].first().to_frame()
    return pp, meta


def summarize(res: pd.DataFrame, gaps: list) -> pd.DataFrame:
    out = []
    for (kind, label), g in pd.concat([res, res.assign(label="all")]).groupby(["kind", "label"]):
        for R, h in g.groupby("R"):
            ok = h[~h["censored"]]
            out.append(dict(table="rule", kind=kind, label=label, R=R, n=len(h),
                            immediate=float((ok["hours"] == 0).sum() / len(h)),
                            censored=float(h["censored"].mean()), mean_hours=float(ok["hours"].mean()),
                            relapse=float(ok["relapse"].mean()) if len(ok) else np.nan))
    gd = pd.DataFrame(gaps, columns=["kind", "label", "length"])
    for (kind, label), g in pd.concat([gd, gd.assign(label="all")]).groupby(["kind", "label"]):
        for R in RS:
            out.append(dict(table="gap", kind=kind, label=label, R=R, n=len(g),
                            gap_ge_R=float((g["length"] >= R).mean())))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- 그림
def fig(sm: pd.DataFrame):
    fig, axes = plt.subplots(1, 3, figsize=(16, 5.6))
    fig.subplots_adjust(left=0.045, right=0.995, top=0.74, bottom=0.2, wspace=0.25)
    fig.text(0.0, 0.985, "Is '6 consecutive bins inside the 95% interval' a sensible recovery rule?",
             fontsize=16, fontweight="bold", ha="left", va="top")
    fig.text(0.0, 0.925, "Recovery rule re-run with R = 1–12 consecutive hourly bins. TiDE, train + 2024. "
             "Dashed line = current choice (R = 6).", fontsize=10.5, color=TEXT2, ha="left", va="top")
    r = sm[sm["table"] == "rule"]
    gp = sm[sm["table"] == "gap"]

    # A: 정상일에서 회복이 늦어지는 비율 (R의 상한)
    ax = axes[0]
    p = r[(r["kind"] == "placebo") & (r["label"] == "all")].sort_values("R")
    ax.plot(p["R"], (1 - p["immediate"]) * 100, color="#4a4a4a", lw=2.2, marker="o", markersize=5)
    ax.plot(p["R"], p["censored"] * 100, color="#4a4a4a", lw=1.6, ls=(0, (4, 2)), marker="s", markersize=4)
    ax.text(p["R"].iloc[-1], (1 - p["immediate"].iloc[-1]) * 100, "  not back at 0 h", fontsize=9, va="center",
            color=TEXT)
    ax.text(p["R"].iloc[-1], p["censored"].iloc[-1] * 100, "  never back in 48 h", fontsize=9, va="center",
            color=TEXT)
    ax.set_title("A. Normal days: rule should say 'back at once'", fontsize=11.5, fontweight="bold", loc="left",
                 pad=22)
    ax.text(0, 1.015, f"placebo windows, n = {int(p['n'].iloc[0]):,}. Lower is better → caps R from above",
            transform=ax.transAxes, fontsize=9, color=TEXT2, va="bottom")
    ax.set_ylabel("% of normal-day windows", color=TEXT2)

    # B: 결론이 R에 얼마나 민감한가 (특보 유형별 '종료 때 이미 회복' 비율). 호우 경보는 n=8이라 뺌
    ax = axes[2]
    ev = r[(r["kind"] == "event")]
    ends = []
    for lab in ["한파 주의보급", "폭염 경보급", "호우 주의보급", "폭염 주의보급"]:
        g = ev[ev["label"] == lab].sort_values("R")
        ax.plot(g["R"], g["immediate"] * 100, color=LABEL_COL[lab], lw=2, marker="o", markersize=4.5)
        ends.append([g["immediate"].iloc[-1] * 100, f"  {rg.LABEL_EN[lab]} (n={int(g['n'].iloc[0])})"])
    ends.sort(key=lambda e: -e[0])          # 라벨이 겹치지 않게 위에서부터 최소 6%p 간격
    for i in range(1, len(ends)):
        ends[i][0] = min(ends[i][0], ends[i - 1][0] - 6)
    for yv, txt in ends:
        ax.text(RS[-1], yv, txt, fontsize=9, va="center")
    ax.set_title("C. Does the conclusion depend on R?", fontsize=11.5, fontweight="bold", loc="left", pad=22)
    ax.text(0, 1.015, "shocked events already back when the alert ends", transform=ax.transAxes, fontsize=9,
            color=TEXT2, va="bottom")
    ax.set_ylabel("% of shocked events", color=TEXT2)
    ax.set_ylim(0, 100)

    # B: 회복 판정 뒤 재발 (이벤트 vs 정상일)
    ax = axes[1]
    for kind, col, name in (("event", "#ec4647", "shocked events"), ("placebo", "#4a4a4a", "normal days")):
        g = r[(r["kind"] == kind) & (r["label"] == "all")].sort_values("R")
        ax.plot(g["R"], g["relapse"] * 100, color=col, lw=2.2, marker="o", markersize=5)
        ax.text(g["R"].iloc[-1], g["relapse"].iloc[-1] * 100, f"  {name}", fontsize=9, va="center")
    ax.set_title("B. New shock after 'recovery' (within 48 h)", fontsize=11.5, fontweight="bold", loc="left",
                 pad=22)
    ax.text(0, 1.015, "gap between the lines = premature recoveries", transform=ax.transAxes, fontsize=9,
            color=TEXT2, va="bottom")
    ax.set_ylabel("% of recovered windows", color=TEXT2)

    for ax in axes:
        ax.axvline(R_NOW, color=TEXT2, lw=1, ls=(0, (3, 2)), zorder=1)
        ax.set_xticks(RS)
        ax.set_xlim(0.5, 12.5)
        if ax is not axes[2]:
            ax.set_ylim(bottom=0)
        ax.set_xlabel("R = consecutive bins inside the interval", fontsize=10, color=TEXT2)
        ax.grid(axis="y", color=LINE, lw=0.6)
        ax.set_axisbelow(True)
        for s in ["top", "right"]:
            ax.spines[s].set_visible(False)
        ax.tick_params(length=0, labelsize=9.5)
        ax.set_xlim(0.5, 15.5 if ax is not axes[2] else 18.5)
    fig.text(0.0, 0.06,
             "Recovery = first time after the alert ends with R consecutive bins inside the 95% interval (not below, "
             "not above), observed for 2 days (m = 2). Shock = 2 consecutive bins below the interval.\n"
             "Shocked events only (clean 48 h after-window); placebo = normal-day windows from train + 2024 with the "
             "same rule applied at the end of the fake event.",
             fontsize=8.8, color=TEXT2, ha="left", va="top", linespacing=1.5)
    out = FIG / "fig16_recovery_rule_check_en.png"
    fig.savefig(out, facecolor="white")
    plt.close(fig)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--placebo", type=Path, default=DEFAULT_PLACEBO)
    args = ap.parse_args()
    pr, em = load_events()
    ev, g1 = eval_windows(pr, em, "event_id", "event")
    pp, pm = load_placebo(args.placebo)
    pl, g2 = eval_windows(pp, pm, "wid", "placebo")
    sm = summarize(pd.concat([ev, pl], ignore_index=True), g1 + g2)
    sm.to_csv(RES / "recovery_rule_check.csv", index=False, encoding="utf-8-sig")
    print("saved", fig(sm).relative_to(ROOT))
    show = sm[(sm["table"] == "rule") & (sm["label"] == "all")].pivot(index="R", columns="kind",
                                                                      values=["immediate", "censored",
                                                                              "mean_hours", "relapse"])
    print(show.round(3).to_string())
    print(sm[(sm["table"] == "gap") & (sm["label"] == "all")].pivot(index="R", columns="kind",
                                                                    values="gap_ge_R").round(3).to_string())


if __name__ == "__main__":
    main()
