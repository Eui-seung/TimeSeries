"""fig17_discrete_to_continuous.png: 발표용 단순판 (대표 역 6개). 53개 역 전체판은 make_fig17b_all53.py.

입력: station_type.csv (요인점수, 저장소 밖 ../프로젝트/data/processed/, 다른 위치면 환경변수 STATION_TYPE_CSV).
실행: python scripts/make_fig17.py  (저장소 루트에서, macOS의 AppleGothic 필요)
"""
import os
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Patch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ST_PATH = os.environ.get('STATION_TYPE_CSV', os.path.join(ROOT, '..', '프로젝트', 'data', 'processed', 'station_type.csv'))
OUT = os.path.join(ROOT, 'figures', 'ppt', 'fig17_discrete_to_continuous.png')

SINGLE = [('역삼', 'Employment'), ('수유', 'Residential'), ('신촌', 'Commercial & Leisure')]
MIXED = ['홍대입구', '강남', '삼성']
COL = {'Employment': '#2a78d6', 'Residential': '#eb6834', 'Commercial & Leisure': '#1baf7a', 'Mixed': '#8a8f98'}
SCORES = [('score_employment', 'Employment'), ('score_residential', 'Residential'), ('score_commercial_leisure', 'Commercial & Leisure')]

mpl.rcParams['font.family'] = 'AppleGothic'
mpl.rcParams['axes.unicode_minus'] = False

st = pd.read_csv(ST_PATH, encoding='utf-8-sig').set_index('station')
rows = [(s, lab) for s, lab in SINGLE] + [(s, 'Mixed') for s in MIXED]
# 유형 확인: 단일형은 station_type.csv의 유형과 같아야 하고, 혼합형은 '복합형'이어야 함
kr = {'Employment': '고용형', 'Residential': '주거형', 'Commercial & Leisure': '상업·여가형'}
for s, lab in rows:
    t = st.loc[s, 'type_kr']
    assert (t == kr[lab]) if lab != 'Mixed' else t.startswith('복합'), (s, t)

Y = [0, 1.15, 2.3, 4.1, 5.25, 6.4]
fig = plt.figure(figsize=(13.33, 7.5))
axL = fig.add_axes([0.03, 0.15, 0.35, 0.64])
axR = fig.add_axes([0.52, 0.15, 0.45, 0.64])
for ax in (axL, axR):
    ax.set_ylim(6.9, -0.8)
    ax.axis('off')

# ---- left: one label per station
axL.set_xlim(0, 1)
for (s, lab), y in zip(rows, Y):
    axL.text(0.0, y, s, fontsize=18, va='center', ha='left')
    txt = 'Excluded (mixed)' if lab == 'Mixed' else lab
    w = 0.60
    axL.add_patch(FancyBboxPatch((0.36, y - 0.31), w, 0.62, boxstyle='round,pad=0,rounding_size=0.04', mutation_aspect=7.6,
                                 fc=COL[lab], ec='none'))
    axL.text(0.36 + w / 2, y, txt, fontsize=15, color='white', va='center', ha='center')

# ---- right: three scores per station
X0, X1 = -1.6, 7.6
LBL = dict(fc='white', ec='none', pad=1.2)          # 점선 위에 놓인 점수 글자가 읽히도록
axR.set_xlim(X0, X1)
axR.plot([0, 0], [-0.65, 6.8], color='#bbbbbb', lw=1.2, zorder=1)
axR.plot([1, 1], [-0.65, 6.8], color='#333333', lw=1.6, ls=(0, (4, 3)), zorder=3)
axR.text(1.1, -0.7, 'old cut-off = 1', fontsize=13, color='#333333', va='bottom', ha='left')
for (s, lab), y in zip(rows, Y):
    for k, ((c, name), dy) in enumerate(zip(SCORES, (-0.3, 0, 0.3))):
        v = st.loc[s, c]
        axR.barh(y + dy, v, height=0.2, color=COL[name], zorder=2)
        txt = f'{v:.1f}'.replace('-0.0', '0.0')
        if v >= 0:
            axR.text(v + 0.12, y + dy, txt, fontsize=14, va='center', ha='left', zorder=5, bbox=LBL)
        else:
            axR.text(v - 0.12, y + dy, txt, fontsize=14, va='center', ha='right', zorder=5, bbox=LBL)

fig.text(0.03 + 0.35 / 2, 0.93, 'Before: one label', fontsize=22, fontweight='bold', ha='center', va='center')
fig.text(0.52 + 0.45 / 2, 0.93, 'After: three scores', fontsize=22, fontweight='bold', ha='center', va='center')
fig.legend(handles=[Patch(color=COL[n], label=n) for _, n in SCORES], loc='center', bbox_to_anchor=(0.745, 0.855), ncol=3, fontsize=14,
           frameon=False, handlelength=1.2, columnspacing=1.6)

fig.add_artist(FancyArrowPatch((0.405, 0.47), (0.495, 0.47), transform=fig.transFigure, arrowstyle='simple,head_width=2.2,head_length=1.6,tail_width=1.0',
                               mutation_scale=28, fc='#333333', ec='none'))
fig.text(0.5, 0.06, 'Every station keeps its three factor scores, so mixed stations stay in the analysis.',
         fontsize=18, ha='center', va='center')

os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=200, facecolor='white')
print('saved', OUT)
