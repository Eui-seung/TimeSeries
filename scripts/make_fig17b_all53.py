"""fig17b_discrete_to_continuous_all53.png: 유형 하나(Before) -> 요인점수 세 개(After).

입력: station_type.csv (요인점수·유형, 저장소 밖 ../프로젝트/data/processed/), 53개 역 목록은 results/event_station_summary_53.csv.
실행: python scripts/make_fig17b_all53.py  (저장소 루트에서, macOS의 AppleGothic 필요)
"""
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle, FancyArrowPatch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ST_PATH = os.environ.get('STATION_TYPE_CSV', os.path.join(ROOT, '..', '프로젝트', 'data', 'processed', 'station_type.csv'))
OUT = os.path.join(ROOT, 'figures', 'ppt', 'fig17b_discrete_to_continuous_all53.png')

STATIONS_9 = ['시청', '역삼', '선릉', '신촌', '혜화', '신사', '서울대입구', '수유', '연신내']
COL = {'Employment': '#2a78d6', 'Residential': '#eb6834', 'Commercial & Leisure': '#1baf7a', 'Mixed': '#8a8f98'}
TYPE_EN = {'고용형': 'Employment', '주거형': 'Residential', '상업·여가형': 'Commercial & Leisure'}
GROUPS = ['Employment', 'Residential', 'Commercial & Leisure', 'Mixed']
SCORES = [('score_employment', 'Employment'), ('score_residential', 'Residential'), ('score_commercial_leisure', 'Commercial\n& Leisure')]

mpl.rcParams['font.family'] = 'AppleGothic'
mpl.rcParams['axes.unicode_minus'] = False

st = pd.read_csv(ST_PATH, encoding='utf-8-sig')
names = pd.read_csv(os.path.join(ROOT, 'results', 'event_station_summary_53.csv'), encoding='utf-8-sig')['역']
d = st[st.station.isin(names)].copy()
assert len(d) == 53
d['group'] = d.type_kr.map(TYPE_EN).fillna('Mixed')
d.loc[~d.type_kr.str.startswith('복합') & ~d.type_kr.isin(TYPE_EN), 'group'] = '?'
assert (d.group != '?').all()
main = {'Employment': 'score_employment', 'Residential': 'score_residential', 'Commercial & Leisure': 'score_commercial_leisure'}
parts = []
for g in GROUPS:
    x = d[d.group == g]
    key = main.get(g)
    x = x.assign(_k=x[key] if key else x[[c for c, _ in SCORES]].max(axis=1)).sort_values('_k', ascending=False)
    parts.append(x)
d = pd.concat(parts).reset_index(drop=True)
assert set(STATIONS_9) <= set(d.station) and d[d.station.isin(STATIONS_9)].group.ne('Mixed').all()

fig = plt.figure(figsize=(16, 13.5))
axL = fig.add_axes([0.02, 0.10, 0.37, 0.78])
axR = fig.add_axes([0.63, 0.10, 0.27, 0.78])

# ---------- Left: one label per station ----------
NC = 3
axL.set_xlim(0, NC)
rows_needed = {g: int(np.ceil((d.group == g).sum() / NC)) for g in GROUPS}
HDR, GAP = 1.25, 0.45
total = sum(HDR + rows_needed[g] for g in GROUPS) + GAP * (len(GROUPS) - 1)
axL.set_ylim(total, 0)
axL.axis('off')
y = 0.0
for g in GROUPS:
    x = d[d.group == g]
    n = len(x)
    label = f'{g} ({n})' if g != 'Mixed' else f'Mixed ({n}) — excluded'
    axL.text(0.0, y + 0.6, label, fontsize=19, fontweight='bold', color=COL[g], va='center')
    y += HDR
    for i, s in enumerate(x.station):
        r, c = divmod(i, NC)
        used = s in STATIONS_9
        if g == 'Mixed':
            fc, ec, tc, hatch = '#e6e7ea', '#b5b8be', '#8a8f98', None
        elif used:
            fc, ec, tc = COL[g], COL[g], 'white'
        else:
            fc, ec, tc = mpl.colors.to_rgba(COL[g], 0.16), mpl.colors.to_rgba(COL[g], 0.45), '#555'
        axL.add_patch(FancyBboxPatch((c + 0.04, y + r + 0.08), 0.92, 0.84, boxstyle='round,pad=0,rounding_size=0.12',
                                     fc=fc, ec=ec, lw=1.2))
        axL.text(c + 0.5, y + r + 0.5, s, fontsize=15 if len(s) < 8 else 12.5, color=tc, ha='center', va='center',
                 fontweight='bold' if used else 'normal')
    y += rows_needed[g] + GAP
axL.set_title('Before: one label per station', fontsize=24, fontweight='bold', pad=14)

# ---------- Right: three scores per station ----------
n = len(d)
cmap = mpl.colormaps['Blues']
vmin, vmax = -1.0, 3.5
M = d[[c for c, _ in SCORES]].to_numpy()
axR.set_xlim(-0.0, 3)
axR.set_ylim(n, 0)
for i in range(n):
    for j in range(3):
        v = M[i, j]
        t = np.clip((v - vmin) / (vmax - vmin), 0, 1)
        axR.add_patch(Rectangle((j, i), 1, 1, fc=cmap(0.08 + 0.82 * t), ec='white', lw=0.8))
        axR.text(j + 0.5, i + 0.5, (f'{v:.2f}'.replace('-0.00', '0.00')), fontsize=10, ha='center', va='center',
                 color='white' if t > 0.55 else '#222')
for i in range(n):
    for j in range(3):
        if M[i, j] >= 1:
            axR.add_patch(Rectangle((j + 0.03, i + 0.03), 0.94, 0.94, fc='none', ec='#111', lw=2.2))
axR.set_yticks(np.arange(n) + 0.5)
axR.set_yticklabels(d.station, fontsize=11)
for lab, s in zip(axR.get_yticklabels(), d.station):
    if s in STATIONS_9:
        lab.set_fontweight('bold')
axR.tick_params(axis='y', length=0, pad=4)
axR.xaxis.tick_top()
axR.set_xticks([0.5, 1.5, 2.5])
axR.set_xticklabels([lab for _, lab in SCORES], fontsize=15)
axR.tick_params(axis='x', length=0, pad=6)
for sp in axR.spines.values():
    sp.set_visible(False)
# group bands on the right edge
start = 0
for g in GROUPS:
    k = int((d.group == g).sum())
    axR.add_patch(Rectangle((3.08, start + 0.1), 0.12, k - 0.2, fc=COL[g], ec='none', clip_on=False))
    if start:
        axR.plot([0, 3], [start, start], color='#444', lw=1.4)
    axR.text(3.32, start + k / 2, g.replace(' & ', '\n& ') + (f'\n({k})'), fontsize=14, color=COL[g],
             fontweight='bold', va='center', ha='left', clip_on=False)
    start += k
axR.set_title('After: three scores per station', fontsize=24, fontweight='bold', pad=62, loc='left', x=-0.55)
axR.text(0, -2.6, 'Black box = score ≥ 1', fontsize=14, color='#111', va='bottom')

# ---------- Arrow & caption ----------
fig.add_artist(FancyArrowPatch((0.405, 0.49), (0.465, 0.49), transform=fig.transFigure, arrowstyle='-|>',
                               mutation_scale=50, lw=5, color='#333'))
fig.text(0.5, 0.035, 'Mixed stations are kept: each station enters with its three factor scores.',
         ha='center', va='center', fontsize=22, fontweight='bold')

os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=200, facecolor='white')
print('saved', OUT, d.group.value_counts().to_dict())
