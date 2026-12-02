"""fig17_discrete_to_continuous.png: 발표용 (53개 역). 왼쪽 Before = 벤다이어그램(혼합형 영역에 빗금), 오른쪽 After = 역 × 점수 3줄 원 그림.

벤다이어그램의 원·영역·역 이름 배치는 legacy/scripts/step6_figures.py의 fig4()와 같은 값을 씀(크기만 줄임).
입력: station_type.csv (요인점수·유형, 저장소 밖 ../프로젝트/data/processed/, 다른 위치면 환경변수 STATION_TYPE_CSV).
실행: python scripts/make_fig17.py  (저장소 루트에서, macOS의 AppleGothic 필요)
다른 판: make_fig17_six_stations.py(fig17_six_stations.png), make_fig17_old.py(fig17_old.png), make_fig17b_all53.py(fig17b).
"""
import os
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ST_PATH = os.environ.get('STATION_TYPE_CSV', os.path.join(ROOT, '..', '프로젝트', 'data', 'processed', 'station_type.csv'))
OUT = os.path.join(ROOT, 'figures', 'ppt', 'fig17_discrete_to_continuous.png')

COL = {'E': '#2a78d6', 'R': '#eb6834', 'C': '#1baf7a'}
NAME = {'E': 'Employment', 'R': 'Residential', 'C': 'Commercial & Leisure'}
SC = {'E': 'score_employment', 'R': 'score_residential', 'C': 'score_commercial_leisure'}
LIGHT, GRAY, INK = '#d9dbe0', '#8a8f98', '#0b0b0b'

mpl.rcParams['font.family'] = 'AppleGothic'
mpl.rcParams['axes.unicode_minus'] = False
mpl.rcParams['hatch.linewidth'] = 0.8

st = pd.read_csv(ST_PATH, encoding='utf-8-sig')
names53 = pd.read_csv(os.path.join(ROOT, 'results', 'event_station_summary_53.csv'), encoding='utf-8-sig')['역']
cls = st[st.status != '분류제외']
f = lambda t: sorted(cls[cls.type_kr == t].station.tolist())          # fig4()와 같은 영역 목록(이름순)
reg = {'E': f('고용형'), 'R': f('주거형'), 'C': f('상업·여가형'), 'CE': f('복합형(상업·여가+고용)'), 'CR': f('복합형(상업·여가+주거)'),
       'RE': f('복합형(주거+고용)'), 'ALL': f('복합형(상업·여가+주거+고용)')}
assert sorted(sum(reg.values(), [])) == sorted(names53), 'Venn 영역의 역이 53개 목록과 다름'
n_mixed = sum(len(reg[k]) for k in ('CE', 'CR', 'RE', 'ALL'))
assert n_mixed == 21
S = st.set_index('station')

# ---------- 인치 좌표 (왼쪽 위 원점, 1단위 = 1인치) ----------
W, H = 13.33, 7.5
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis('off')

# ---------- 왼쪽: Before (벤다이어그램, fig4()와 같은 지오메트리) ----------
U = 0.463                                   # 벤다이어그램 1단위 = 0.463인치
CX, TOP = 2.68, 1.6                         # 벤다이어그램 x=0의 위치, y=4.95(위 끝)의 위치
VX = lambda x: CX + U * np.asarray(x)
VY = lambda y: TOP + U * (4.95 - np.asarray(y))
r = 3.4
cen = {'E': (0, 1.55), 'R': (-1.95, -1.6), 'C': (1.95, -1.6)}
for k, (x, y) in cen.items():
    ax.add_patch(Circle((VX(x), VY(y)), r * U, fc=COL[k], alpha=0.13, ec='none', zorder=1))
    ax.add_patch(Circle((VX(x), VY(y)), r * U, fc='none', ec=COL[k], lw=2.0, zorder=3))
gx, gy = np.meshgrid(np.linspace(-6, 6, 1200), np.linspace(-5.2, 5.3, 1050))
inn = {k: (gx - x) ** 2 + (gy - y) ** 2 <= r * r for k, (x, y) in cen.items()}
masks = {'E': inn['E'] & ~inn['R'] & ~inn['C'], 'R': inn['R'] & ~inn['E'] & ~inn['C'], 'C': inn['C'] & ~inn['E'] & ~inn['R'], 'CE': inn['C'] & inn['E'] & ~inn['R'],
         'CR': inn['C'] & inn['R'] & ~inn['E'], 'RE': inn['R'] & inn['E'] & ~inn['C'], 'ALL': inn['E'] & inn['R'] & inn['C']}
overlap = masks['CE'] | masks['CR'] | masks['RE'] | masks['ALL']
cs = ax.contourf(VX(gx), VY(gy), overlap.astype(float), levels=[0.5, 1.5], colors='none', hatches=['////'], zorder=2)
cs.set_edgecolor('#c3c5ca'); cs.set_linewidth(0)

per = {'E': 4, 'R': 3, 'C': 3, 'CE': 2, 'CR': 2, 'RE': 1, 'ALL': 2}
fs0 = {'E': 11, 'R': 11, 'C': 11, 'CE': 9.5, 'CR': 9.5, 'RE': 9.5, 'ALL': 9.5}
FSC = 0.72                                   # 글자 크기를 그림 크기에 맞춰 줄임
shift = {'E': (0, 0.35), 'R': (-0.25, 0.0), 'C': (0.7, 0.15), 'CE': (-0.05, -0.05), 'CR': (0, -0.05), 'RE': (-0.1, 0.05), 'ALL': (0, 0.0)}
wrap = lambda nm, k: '\n'.join(', '.join(nm[i:i + k]) + (',' if i + k < len(nm) else '') for i in range(0, len(nm), k))
for k, nm in reg.items():
    m = masks[k]
    cx, cy = gx[m].mean(), gy[m].mean()
    dx, dy = shift[k]
    txt = wrap(nm, per[k])
    if k == 'CE' and '동대문역사문화공원' in nm:
        rest = [n for n in nm if n != '동대문역사문화공원']
        txt = ', '.join(rest[:3]) + ',\n동대문역사문화공원,\n' + wrap(rest[3:], 2)
    ax.text(VX(cx + dx), VY(cy + dy), txt, ha='center', va='center', fontsize=fs0[k] * FSC, color=INK, zorder=5, linespacing=1.45)
ax.text(VX(0), VY(1.55 + r) - 0.12, 'Employment', ha='center', va='bottom', fontsize=14, color=INK)
ax.text(VX(-1.95), VY(-1.6 - r) + 0.12, 'Residential', ha='center', va='top', fontsize=14, color=INK)
ax.text(VX(1.95), VY(-1.6 - r) + 0.12, 'Commercial & Leisure', ha='center', va='top', fontsize=14, color=INK)
# 빗금 설명 (작은 글씨)
sx, sy = VX(3.2), VY(4.55)
ax.add_patch(Rectangle((sx, sy - 0.1), 0.3, 0.2, fc='none', ec='#c3c5ca', hatch='////', lw=0))
ax.text(sx + 0.38, sy, f'excluded before\n(mixed, {n_mixed})', fontsize=11, color=GRAY, va='center', ha='left', linespacing=1.2)

# ---------- 가운데: 작은 화살표 ----------
ax.annotate('', xy=(5.62, 3.4), xytext=(5.3, 3.4), arrowprops=dict(arrowstyle='simple,head_width=1.0,head_length=0.8,tail_width=0.45', fc='#333333', ec='none'), zorder=5)

# ---------- 오른쪽: After (53개 역 × 3줄) ----------
sing = {k: S.loc[reg[k]].sort_values(SC[k], ascending=False).index.tolist() for k in 'ERC'}     # 단일형은 해당 점수 내림차순
order = sing['E'] + sing['R'] + sing['C'] + reg['CE'] + reg['CR'] + reg['RE'] + reg['ALL']        # 혼합형은 영역별(이름순)
groups = [('Employment-only', len(sing['E'])), ('Residential-only', len(sing['R'])), ('Commercial-only', len(sing['C'])), ('Mixed', n_mixed)]
assert len(order) == 53
GX0, GX1 = 5.85, 13.2
P = (GX1 - GX0) / 53                         # 열 간격 (약 0.139인치)
xs = GX0 + P * (np.arange(53) + 0.5)
ROWY = {'E': 2.3, 'R': 3.0, 'C': 3.7}     # 원이 놓이는 줄
DIA = 0.15                                   # 점수 1일 때 지름(인치). 원 면적이 점수에 비례: 지름 = DIA * sqrt(점수)

ax.text((GX0 + GX1) / 2 + 0.1, 0.45, 'After: three scores for all 53 stations', fontsize=18, ha='center', va='center')
ax.text(CX, 0.45, 'Before: one label per station', fontsize=18, ha='center', va='center')

# 그룹 이름 + 괄호선 + 세로 구분선
start = 0
for gi, (gname, n) in enumerate(groups):
    x0, x1 = GX0 + P * start, GX0 + P * (start + n)
    ax.plot([x0 + 0.03, x1 - 0.03], [1.68, 1.68], color='#b5b8be', lw=1.2)
    tx = (x0 + x1) / 2 + (0.4 if gname == 'Commercial-only' else 0)
    ax.text(tx, 1.58, f'{gname}\n({n})', fontsize=13, ha='center', va='bottom', color=INK, linespacing=1.15)
    if gi:
        ax.plot([x0, x0], [1.78, 4.05], color='#dcdde0', lw=0.9, zorder=0)
    start += n

for k in 'ERC':
    ax.text(GX0, ROWY[k] - 0.38, NAME[k], fontsize=14, color=COL[k], ha='left', va='center')
    for x, s in zip(xs, order):
        v = float(S.loc[s, SC[k]])
        if v <= 0:
            continue                                                  # 음수는 0으로: 원 없음
        d = DIA * np.sqrt(v)
        ax.add_patch(Circle((x, ROWY[k]), d / 2, fc=COL[k] if v >= 1 else LIGHT, ec='none', zorder=2))
# 역 이름: 열 간격(0.139인치)이 10pt 글자 폭과 같아 붙으므로 두 단으로 엇갈려 배치. 아래 단(홀수 번째)에는 가는 안내선.
NY0, GLYPH = 4.15, 0.139                      # 위 단의 시작 y, 글자 하나의 세로 길이(인치, 10pt)
ext = [GLYPH * len(s) for s in order]
bottom = 0
for i, (x, s) in enumerate(zip(xs, order)):
    if i % 2 == 0:
        y = NY0
    else:
        nb = [ext[j] for j in (i - 1, i + 1) if 0 <= j < 53]
        y = NY0 + max(nb) + 0.12
        ax.plot([x, x], [NY0 - 0.12, y - 0.03], color='#c9cbd0', lw=0.7, zorder=0)
    ax.text(x, y, s, rotation=90, ha='center', va='top', fontsize=10, color=INK)
    bottom = max(bottom, y + ext[i])
print('이름 아래 끝(인치):', round(bottom, 2))

# 원 크기 범례와 색 규칙
ly = max(6.3, bottom + 0.3)
ax.text(GX0, ly, 'Circle area = score:', fontsize=14, va='center', ha='left')
lx = GX0 + 1.95
for v in (1, 3, 6):
    d = DIA * np.sqrt(v)
    ax.add_patch(Circle((lx, ly), d / 2, fc='#9a9ca3', ec='none'))
    ax.text(lx + d / 2 + 0.08, ly, str(v), fontsize=14, va='center', ha='left')
    lx += d / 2 + 0.55
ax.text(lx + 0.35, ly, 'colored = score ≥ 1', fontsize=14, va='center', ha='left')

ax.text(W / 2, 7.1, 'Mixed stations are no longer dropped: all 53 stations enter with their three scores.', fontsize=16, ha='center', va='center')

os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=200, facecolor='white')
print('saved', OUT)
