"""fig17_six_stations.png: 발표용 표 형태 (대표 6개 역). Before 라벨 하나 -> After 점수 세 개. 현재 fig17은 make_fig17.py.

입력: station_type.csv (요인점수, 저장소 밖 ../프로젝트/data/processed/, 다른 위치면 환경변수 STATION_TYPE_CSV).
실행: python scripts/make_fig17_six_stations.py  (저장소 루트에서, macOS의 AppleGothic 필요)
다른 판: make_fig17_old.py(fig17_old.png), make_fig17b_all53.py(fig17b).
"""
import os
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ST_PATH = os.environ.get('STATION_TYPE_CSV', os.path.join(ROOT, '..', '프로젝트', 'data', 'processed', 'station_type.csv'))
OUT = os.path.join(ROOT, 'figures', 'ppt', 'fig17_six_stations.png')

SINGLE = [('역삼', 'Employment'), ('수유', 'Residential'), ('신촌', 'Commercial & Leisure')]
MIXED = ['홍대입구', '강남', '삼성']
COL = {'Employment': '#2a78d6', 'Residential': '#eb6834', 'Commercial & Leisure': '#1baf7a'}
GRAY, LIGHT = '#8a8f98', '#d9dbe0'
SCORES = [('score_employment', 'Employment'), ('score_residential', 'Residential'), ('score_commercial_leisure', 'Commercial & Leisure')]
KR = {'Employment': '고용형', 'Residential': '주거형', 'Commercial & Leisure': '상업·여가형'}

mpl.rcParams['font.family'] = 'AppleGothic'
mpl.rcParams['axes.unicode_minus'] = False

st = pd.read_csv(ST_PATH, encoding='utf-8-sig').set_index('station')
for s, lab in SINGLE:
    assert st.loc[s, 'type_kr'] == KR[lab], (s, st.loc[s, 'type_kr'])
for s in MIXED:
    assert st.loc[s, 'type_kr'].startswith('복합'), (s, st.loc[s, 'type_kr'])

# 인치 단위 좌표(왼쪽 위가 원점)로 표를 그림
W, H = 13.33, 7.5
fig = plt.figure(figsize=(W, H))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W); ax.set_ylim(H, 0); ax.axis('off')

X_GROUP, X_NAME, X_CHIP = 0.3, 1.55, 3.05
X_BAR = [5.4, 7.95, 10.5]            # 세 막대 칸의 0 위치
UNIT = 0.30                          # 점수 1당 인치 (축 0~7 = 2.1인치, 세 칸 같음)
BAR_H = 0.30
ROWS = [(s, lab, 1.95 + 0.7 * i) for i, (s, lab) in enumerate(SINGLE)] + [(s, None, 4.35 + 0.7 * i) for i, s in enumerate(MIXED)]

# 제목 줄과 열 제목
ax.text(X_CHIP, 0.55, 'Before: one label', fontsize=18, va='center', ha='left')
ax.text((X_BAR[0] + X_BAR[2] + 7 * UNIT) / 2, 0.55, 'After: three scores (colored = score ≥ 1)', fontsize=18, va='center', ha='center')
for x0, (_, name) in zip(X_BAR, SCORES):
    ax.text(x0 + 3.5 * UNIT, 1.2, name, fontsize=14, va='center', ha='center', color=COL[name])

for s, lab, y in ROWS:
    ax.text(X_NAME, y, s, fontsize=18, va='center', ha='left')
    chip, fc = ('Excluded', GRAY) if lab is None else (lab, COL[lab])
    ax.text(X_CHIP, y, chip, fontsize=14, color='white', va='center', ha='left',
            bbox=dict(boxstyle='round,pad=0.3,rounding_size=0.8', fc=fc, ec='none'))
    for x0, (c, name) in zip(X_BAR, SCORES):
        v = float(st.loc[s, c])
        if v <= 0:
            continue                                     # 음수와 0은 막대도 숫자도 없음
        on = v >= 1
        ax.add_patch(Rectangle((x0, y - BAR_H / 2), min(v, 7) * UNIT, BAR_H, fc=COL[name] if on else LIGHT, ec='none'))
        if on:
            ax.text(x0 + min(v, 7) * UNIT + 0.08, y, f'{v:.1f}', fontsize=14, va='center', ha='left')

# 단일형 / 혼합형 구분선과 왼쪽 글씨
ax.plot([0.3, 13.0], [3.85, 3.85], color='#d0d2d6', lw=1.0)
ax.text(X_GROUP, ROWS[1][2], 'Single-type', fontsize=14, color=GRAY, va='center', ha='left')
ax.text(X_GROUP, ROWS[4][2], 'Mixed', fontsize=14, color=GRAY, va='center', ha='left')

ax.text(W / 2, 6.85, 'Mixed stations are no longer dropped: every station enters with its three scores.',
        fontsize=16, va='center', ha='center')

os.makedirs(os.path.dirname(OUT), exist_ok=True)
fig.savefig(OUT, dpi=200, facecolor='white')
print('saved', OUT)
