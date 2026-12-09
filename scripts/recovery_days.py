"""회복까지 걸린 일수 분포: 가림 길이(7일, 14일)에 따라 회복일이 가림 끝 직후에 몰리는지 확인.

판정 규칙 (K=1, M=2):
- 특보 구간 = 특보일(any_alert=1)이 이어진 기간. 해제일 = 구간의 마지막 특보일
- 영향 있음(K=1): 특보 구간 안에서 실제값이 기준선 95% 하한(lo)보다 낮은 날이 1일 이상
- 회복(M=2): 해제 후 1일째부터 보면서, 실제값 >= lo인 관측일이 2일 연속 이어지면 회복.
  회복일 = 그 2일 중 첫날의 '해제 후 며칠째'
- MASK_COLS(공휴일 등) 날은 일별 결과에 없으므로 건너뛰고 다음 관측일과 연속으로 봄
- 회복 전에 다음 특보가 시작되거나 2024-12-31에 도달하면 '판정 불가(중도 절단)'
- 영향 없음으로 판정된 구간은 회복일 분포에서 뺌

가림 끝 직후(7일 가림이면 해제 후 8~9일째)에 회복이 몰리면, 그건 실제 회복이 아니라
가림이 끝나 기준선이 하루 앞 예측(전날 실제값 반영)으로 바뀌면서 생긴 착시일 가능성이 큼.

실행:
  python scripts/recovery_days.py                 # SARIMAX 기준선(sarimaxbl)
  python scripts/recovery_days.py --model bsts    # BSTS 최대우도 기준선
출력: results/recovery_days_<model>.csv, results/figures/recovery_days_<model>.png
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bsts_model as B                                       # noqa: E402

K, M = 1, 2
MAX_DAY = 18                                                # 그림의 x축 끝 (해제 후 일수)
FILES = {'sarimax': 'sarimaxbl', 'bsts': 'bsts', 'bayes': 'bstsbayes'}
NAMES = {'sarimax': 'SARIMAX 기준선', 'bsts': 'BSTS(최대우도) 기준선', 'bayes': 'BSTS(베이지안) 기준선'}

INK, INK2, GRID, SURFACE = '#0b0b0b', '#52514e', '#e6e5e1', '#fcfcfb'
BAR, BAR_HI, CENSOR, MASKED = '#2a78d6', '#c2410c', '#a3a29e', '#eceae4'
plt.rcParams.update({'font.family': 'Malgun Gothic', 'axes.unicode_minus': False, 'figure.facecolor': SURFACE,
                     'axes.facecolor': SURFACE, 'axes.edgecolor': GRID, 'axes.labelcolor': INK2, 'xtick.color': INK2,
                     'ytick.color': INK2, 'font.size': 10})


def episodes(station, daily):
    """한 역, 한 가림 설정의 특보 구간별 판정 결과"""
    s = B.load(station)
    alert = s.any_alert.fillna(0).values == 1
    dates = s.index
    d = daily.set_index('date')
    rows, i, n = [], 0, len(alert)
    while i < n:
        if not alert[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and alert[j + 1]:
            j += 1
        start, end = dates[i], dates[j]
        inside = d.loc[(d.index >= start) & (d.index <= end)]
        impact = int((inside.total < inside.lo).sum()) >= K if len(inside) else False
        # 해제 후: 다음 특보 전까지
        k = j + 1
        while k < n and not alert[k]:
            k += 1
        nxt = dates[k] if k < n else None
        post = d.loc[(d.index > end) & ((d.index < nxt) if nxt is not None else True)]
        post = post.assign(h=(post.index - end).days)
        ok = (post.total >= post.lo).values
        rec = None
        for t in range(len(ok) - M + 1):
            if ok[t:t + M].all():
                rec = int(post.h.iloc[t])
                break
        rows.append({'station': station, 'start': start, 'end': end, 'alert_days': j - i + 1,
                     'observed_in_alert': len(inside), 'impact': impact, 'recovery_day': rec,
                     'censored': rec is None, 'gap_to_next': (nxt - end).days if nxt is not None else np.nan,
                     'period': 'train' if end <= B.TRAIN_END else 'validation'})
        i = j + 1
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model', choices=list(FILES), default='sarimax')
    a = ap.parse_args()
    daily = pd.read_csv(B.RESULTS / f'{FILES[a.model]}_daily.csv', encoding='utf-8-sig', parse_dates=['date'])
    rows = []
    for after in B.AFTER_OPTIONS:
        for st in B.C.STATIONS:
            sub = daily[(daily.station == st) & (daily.after == after)]
            for r in episodes(st, sub):
                rows.append({'after': after, **r})
    E = pd.DataFrame(rows)
    E = E[E.observed_in_alert > 0]                           # 구간 전체가 초기화 구간·가린 날이면 뺌
    out = B.RESULTS / f'recovery_days_{a.model}.csv'
    E.to_csv(out, index=False, encoding='utf-8-sig')

    # 요약 출력
    print(f'[{NAMES[a.model]}] K={K}, M={M}')
    for after in B.AFTER_OPTIONS:
        e = E[E.after == after]
        imp = e[e.impact]
        rec = imp[~imp.censored]
        boundary = rec.recovery_day.isin([after + 1, after + 2])
        print(f'\n가림 {after}일: 특보 구간 {len(e)}개, 영향 있음 {len(imp)}개, 회복 판정 {len(rec)}개, 판정 불가 {int(imp.censored.sum())}개')
        print(f'  회복일이 가림 끝 직후(해제 후 {after + 1}~{after + 2}일째)인 비율: {boundary.mean() * 100:.1f}% ({int(boundary.sum())}/{len(rec)})')
        print(f'  가림 안(1~{after}일째)에서 회복: {int((rec.recovery_day <= after).sum())}개, 가림 밖({after + 1}일째 이후): {int((rec.recovery_day > after).sum())}개')
        vc = rec.recovery_day.value_counts().sort_index()
        print('  회복일 분포:', ', '.join(f'{int(k)}일:{v}' for k, v in vc.items()))

    # 같은 특보 구간이 두 설정에서 어떻게 판정됐는지
    P = E[E.impact].pivot_table(index=['station', 'start'], columns='after', values='recovery_day', aggfunc='first')
    both = P.dropna()
    if len(both):
        moved = both[(both[7] >= 8) & (both[7] <= 9)]
        print(f'\n두 설정 모두 회복 판정된 구간 {len(both)}개 중, 7일 가림에서 8~9일째 회복이던 {len(moved)}개가 14일 가림에서는:')
        if len(moved):
            print('  ', moved[14].value_counts().sort_index().to_dict())

    # 그림: 가림 길이별 회복일 분포 (영향 있음 구간만)
    fig, axes = plt.subplots(len(B.AFTER_OPTIONS), 1, figsize=(10, 6.4), sharex=True, constrained_layout=True)
    ymax = 0
    for ax, after in zip(axes, B.AFTER_OPTIONS):
        imp = E[(E.after == after) & E.impact]
        rec = imp[~imp.censored]
        cnt = rec.recovery_day.value_counts().reindex(range(1, MAX_DAY + 1), fill_value=0)
        ymax = max(ymax, cnt.max())
        ax.axvspan(0.5, after + 0.5, color=MASKED, zorder=0, lw=0)
        colors = [BAR_HI if after + 1 <= h <= after + 2 else BAR for h in cnt.index]
        ax.bar(cnt.index, cnt.values, width=0.8, color=colors, zorder=2, edgecolor=SURFACE, linewidth=1)
        late = int((rec.recovery_day > MAX_DAY).sum())
        cen = int(imp.censored.sum())
        ax.text(0.99, 0.95, f'영향 있음 {len(imp)}개 · 회복 판정 {len(rec)}개\n판정 불가(다음 특보·기간 끝) {cen}개'
                + (f' · {MAX_DAY}일 초과 {late}개' if late else ''),
                transform=ax.transAxes, ha='right', va='top', color=INK2, fontsize=9)
        ax.text(after / 2 + 0.5, 0.95, f'가림 구간 (해제 후 1~{after}일)', transform=ax.get_xaxis_transform(),
                ha='center', va='top', color=INK2, fontsize=9)
        ax.set_title(f'해제 후 {after}일까지 가림', loc='left', color=INK, fontsize=11)
        ax.set_ylabel('특보 구간 수')
        ax.grid(axis='y', color=GRID, lw=0.8, zorder=1)
        ax.spines[['top', 'right']].set_visible(False)
    for ax in axes:
        ax.set_ylim(0, ymax * 1.25)
    axes[-1].set_xlabel('회복까지 걸린 일수 (특보 해제 후 며칠째)')
    axes[-1].set_xticks(range(1, MAX_DAY + 1))
    fig.suptitle(f'회복일 분포 — {NAMES[a.model]}, K={K} · M={M}, 9개 역 2014~2024  (주황 = 가림 끝 직후 2일)',
                 x=0.01, ha='left', color=INK, fontsize=12)
    B.RESULTS.joinpath('figures').mkdir(exist_ok=True)
    fig_path = B.RESULTS / 'figures' / f'recovery_days_{a.model}.png'
    fig.savefig(fig_path, dpi=150)
    print(f'\n저장: {out}\n      {fig_path}')


if __name__ == '__main__':
    main()
