"""fig17_discrete_to_continuous.png: 발표용 (53개 역). 왼쪽 Before = 벤다이어그램(혼합형 영역에 빗금), 오른쪽 After = 53개 역을 세로로 나열하고 점수 3열 가로 막대(0~7).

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
W, H = 13.33, 10.9
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis('off')

# ---------- 왼쪽: Before (벤다이어그램, fig4()와 같은 지오메트리) ----------
U = 0.463                                   # 벤다이어그램 1단위 = 0.463인치
CX, TOP = 2.68, 2.8                         # 벤다이어그램 x=0의 위치, y=4.95(위 끝)의 위치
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
ax.annotate('', xy=(5.62, 5.3), xytext=(5.3, 5.3), arrowprops=dict(arrowstyle='simple,head_width=1.0,head_length=0.8,tail_width=0.45', fc='#333333', ec='none'), zorder=5)

# ---------- 오른쪽: After (53개 역을 세로로 한 줄씩, 점수 3열 가로 막대) ----------
sing = {k: S.loc[reg[k]].sort_values(SC[k], ascending=False).index.tolist() for k in 'ERC'}     # 단일형은 해당 점수 내림차순
order = sing['E'] + sing['R'] + sing['C'] + reg['CE'] + reg['CR'] + reg['RE'] + reg['ALL']        # 혼합형은 영역별(이름순)
groups = [('Employment-only', len(sing['E'])), ('Residential-only', len(sing['R'])), ('Commercial-only', len(sing['C'])), ('Mixed', n_mixed)]
assert len(order) == 53
PITCH, GAP = 0.14, 0.12                       # 줄 간격, 그룹 사이 간격(인치)
Y0 = 1.8
X_GRP, X_NAME = 5.85, 7.75
X_BAR = [9.0, 10.4, 11.8]                     # 세 열의 0 위치
UNIT = 0.18                                   # 점수 1당 인치: 축 0~7 = 1.26인치, 세 열 같음
BH = 0.095

ax.text(CX, 0.45, 'Before: one label per station', fontsize=18, ha='center', va='center')
ax.text((X_GRP + 13.2) / 2, 0.45, 'After: three scores for all 53 stations', fontsize=18, ha='center', va='center')
for x0, k, lab in zip(X_BAR, 'ERC', ['Employment', 'Residential', 'Commercial\n& Leisure']):
    ax.text(x0 + 3.5 * UNIT, 1.3, lab, fontsize=13, color=COL[k], ha='center', va='center', linespacing=1.1)

y = Y0
i = 0
for gi, (gname, n) in enumerate(groups):
    if gi:
        ax.plot([X_GRP, 13.2], [y - GAP / 2 - 0.0, y - GAP / 2], color='#b5b8be', lw=1.0)   # 그룹 사이 얇은 가로선
    ytop = y
    for s_ in order[i:i + n]:
        ax.text(X_NAME, y, s_, fontsize=9, ha='left', va='center', color=INK)
        for x0, k in zip(X_BAR, 'ERC'):
            v = float(S.loc[s_, SC[k]])
            if v <= 0:
                continue                                              # 음수는 0으로: 막대 없음
            on = v >= 1
            ax.add_patch(Rectangle((x0, y - BH / 2), min(v, 7) * UNIT, BH, fc=COL[k] if on else LIGHT, ec='none', zorder=2))
            if on:
                ax.text(x0 + min(v, 7) * UNIT + 0.05, y, f'{v:.1f}', fontsize=9, ha='left', va='center', color=INK)
        y += PITCH
    ymid = (ytop + y - PITCH) / 2
    if gname == 'Mixed':                                              # 이전에 제외됐던 혼합형: 옅은 회색 배경 띠와 작은 설명
        ax.add_patch(Rectangle((X_GRP - 0.05, ytop - PITCH / 2), 13.25 - X_GRP + 0.05, y - ytop, fc='#eef0f2', ec='none', zorder=0))
        ax.text(X_GRP, ymid - 0.12, f'{gname} ({n})', fontsize=12, ha='left', va='center', color=INK)
        ax.text(X_GRP, ymid + 0.14, 'previously excluded', fontsize=10.5, ha='left', va='center', color=GRAY)
    else:
        ax.text(X_GRP, ymid, f'{gname} ({n})', fontsize=12, ha='left', va='center', color=INK)
    i += n
    y += GAP
ybot = y - GAP
for x0 in X_BAR:
    ax.plot([x0, x0], [Y0 - 0.08, ybot + 0.02 - PITCH * 0], color='#d5d7da', lw=0.8, zorder=1)   # 0 위치 기준선

ax.text(X_BAR[0], ybot + 0.32, 'colored = score \u2265 1', fontsize=14, va='center', ha='left')
ax.text(W / 2, H - 0.35, 'Mixed stations are no longer dropped: all 53 stations enter with their three scores.', fontsize=16, ha='center', va='center')

os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=200, facecolor='white')
print('saved', OUT)
