"""기상청 관측지점 정보(data/raw/META_*.csv) + 역 좌표 -> AWS 위치 이력과 역별 기간별 가장 가까운 AWS 지점.

산출물 (data/processed/)
  aws_stn_history.csv    aws_id, aws_name, 시작일, 종료일, 위도, 경도  (2014-01-01~2025-12-31로 자른 위치 이력, 같은 좌표가 이어지면 한 줄)
  station_aws_map.csv    역, 시작일, 종료일, aws_id, aws_name, 거리_km  (종료일 포함. 배정 지점이나 그 지점의 위치가 바뀌면 줄을 나눔)
입력 지점은 팀원 날씨 자료(weather_hourbin_aws)의 27개. 역 좌표는 station_coords_53.csv (make_station_coords_53.py).
시작일 이상 종료일 미만 구간으로 위치가 유효하다고 보고, 종료일이 비어 있으면 현재까지.
"""
import glob
import numpy as np
import pandas as pd

START, END = pd.Timestamp('2014-01-01'), pd.Timestamp('2025-12-31')
IDS = [*range(400, 420), 421, 423, 424, 425, 509, 510, 889]


def km(lat1, lon1, lat2, lon2):
    p = np.pi / 180
    a = np.sin((lat2 - lat1) * p / 2) ** 2 + np.cos(lat1 * p) * np.cos(lat2 * p) * np.sin((lon2 - lon1) * p / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(a))


m = pd.read_csv(glob.glob('data/raw/META_*.csv')[0], encoding='cp949', parse_dates=['시작일', '종료일'])
m = m[m.지점.isin(IDS)].copy()
m['종료일'] = m.종료일.fillna(END + pd.Timedelta(days=1))            # [시작, 종료) 구간
m['시작일'] = m.시작일.clip(lower=START)
m['종료일'] = m.종료일.clip(upper=END + pd.Timedelta(days=1))
m = m[m.시작일 < m.종료일].sort_values(['지점', '시작일', '종료일'])

hist = []
for aid, x in m.groupby('지점'):
    name = x.지점명.iloc[-1]
    cur = None
    for r in x.itertuples():
        pos = (round(r.위도, 4), round(r.경도, 4))
        if cur is not None and cur['pos'] == pos and r.시작일 <= cur['end']:
            cur['end'] = max(cur['end'], r.종료일)
        else:
            if cur is not None:
                hist.append(cur)
            cur = dict(aws_id=aid, aws_name=name, start=r.시작일, end=r.종료일, pos=pos, lat=r.위도, lon=r.경도)
    hist.append(cur)
H = pd.DataFrame(hist)
for aid, x in H.groupby('aws_id'):                                  # 2014~2025 전체가 빈틈없이 덮이는지
    assert x.start.iloc[0] == START and x.end.iloc[-1] == END + pd.Timedelta(days=1), aid
    assert (x.start.values[1:] == x.end.values[:-1]).all(), f'{aid} 위치 이력에 틈/겹침'
assert H.aws_id.nunique() == 27
out = H.assign(시작일=H.start.dt.date, 종료일=(H.end - pd.Timedelta(days=1)).dt.date)[['aws_id', 'aws_name', '시작일', '종료일', 'lat', 'lon']]
out = out.rename(columns={'lat': '위도', 'lon': '경도'})
out.to_csv('data/processed/aws_stn_history.csv', index=False, encoding='utf-8-sig')

S = pd.read_csv('data/processed/station_coords_53.csv')
cuts = sorted(set(H.start) | {END + pd.Timedelta(days=1)})
rows = []
for s in S.itertuples():
    segs = []
    for a, b in zip(cuts[:-1], cuts[1:]):
        v = H[(H.start <= a) & (H.end > a)].copy()
        v['d'] = km(s.위도, s.경도, v.lat.values, v.lon.values)
        r = v.loc[v.d.idxmin()]
        key = (r.aws_id, r.pos)
        if segs and segs[-1]['key'] == key:
            segs[-1]['end'] = b
        else:
            segs.append(dict(key=key, start=a, end=b, aws_id=r.aws_id, aws_name=r.aws_name, d=r.d))
    for g in segs:
        rows.append((s.역, g['start'].date(), (g['end'] - pd.Timedelta(days=1)).date(), g['aws_id'], g['aws_name'], round(g['d'], 3)))
M = pd.DataFrame(rows, columns=['역', '시작일', '종료일', 'aws_id', 'aws_name', '거리_km'])
M.to_csv('data/processed/station_aws_map.csv', index=False, encoding='utf-8-sig')
print(out.shape, M.shape, M.역.nunique())
