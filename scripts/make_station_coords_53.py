"""서울시 역사마스터(data/raw) -> 53개 분류 역 좌표 data/processed/station_coords_53.csv.

괄호 부분을 떼고 1~9호선만 남긴 뒤 역명이 정확히 같은 줄을 찾음. 환승역은 노선별 좌표의 평균 한 점.
삼성(2호선)·신촌(2호선)은 1~9호선만 남기면 2호선 한 줄뿐이라 따로 처리하지 않아도 같음.
"""
import re
import pandas as pd

m = pd.read_csv('data/raw/서울시 역사마스터 정보.csv', encoding='cp949')
m = m[m.호선.isin([f'{i}호선' for i in range(1, 10)])].copy()
m['역'] = m.역사명.map(lambda x: re.sub(r'\(.*?\)', '', x).strip())
names = list(pd.read_csv('results/station_scores_53.csv')['역'])
g = m[m.역.isin(names)].groupby('역').agg(위도=('위도', 'mean'), 경도=('경도', 'mean'), 사용한_노선_수=('호선', 'nunique'))
g = g.reindex(names)
assert g.위도.notna().all(), g[g.위도.isna()].index.tolist()
g = g.rename(columns={'사용한_노선_수': '사용한 노선 수'}).round(6).reset_index()
g.to_csv('data/processed/station_coords_53.csv', index=False, encoding='utf-8-sig')
print(g.shape, g['사용한 노선 수'].value_counts().to_dict())
