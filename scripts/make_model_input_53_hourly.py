"""53개 분류 역 x 날짜 x time_bin 모델 입력 (지하철 시간대 + 배정된 AWS 날씨 + 날짜 단위 변수). 모형은 돌리지 않음.

입력
  ../프로젝트/data/processed/station_date_hour.csv.gz   지하철 시간대 2014~2024 (프로젝트 폴더는 수정하지 않음)
  ../프로젝트/rawdata + station_map.csv                  2025 원본을 같은 역명 통일 규칙(step3 build_hourly)으로 시간대 표로 만듦
  data/raw/teammate_hourly/weather_hourbin_aws.csv       팀원 AWS 시간대 날씨 2014~2025 (git에 올리지 않음)
  data/processed/station_aws_map.csv                     역 x 기간 -> 배정된 AWS (make_station_aws_map.py)
  data/processed/model_input_53stations.csv.gz           날짜 단위 변수
출력  data/processed/model_input_53_hourly.csv.gz, data/processed/hourly_checks.txt(보고용 점검표)
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd

PROJ = Path('../프로젝트')
sys.path.insert(0, str(PROJ / 'scripts'))
from common import load_interim, HLAB            # noqa: E402  (프로젝트 폴더의 전처리 함수)
from step3_apply_map import build_hourly         # noqa: E402

BINS = HLAB                                       # before_06, h06_07 ... h23_24, after_24
S53 = pd.read_csv('data/processed/station_coords_53.csv')['역'].tolist()
log = []


def P(*a):
    s = ' '.join(str(x) for x in a)
    print(s)
    log.append(s)


# ---- 1) 지하철 시간대: 2014~2024 + 2025
old = pd.read_csv(PROJ / 'data/processed/station_date_hour.csv.gz', encoding='utf-8-sig', parse_dates=['date'])
SM = pd.read_csv(PROJ / 'data/processed/station_map.csv')
T25, n_zero, one = build_hourly(load_interim([2025]), SM)
P(f'2025 시간대 표: {T25.shape}, 역 {T25.station.nunique()}개, 역-일 합계 0 제거 {n_zero}, 한쪽만 0 NaN {len(one)}')
H = pd.concat([old, T25], ignore_index=True)
H['split'] = np.where(H.date.dt.year <= 2024, 'train', 'test')
P(f'station_date_hour 2014~2025: {H.shape}, 기간 {H.date.min().date()}~{H.date.max().date()}, 역 {H.station.nunique()}개')

# 2025 시간대 합 vs station_daily 2025
sd = pd.read_csv('data/processed/station_daily.csv.gz', parse_dates=['date'])
sd25 = sd[sd.date.dt.year == 2025].set_index(['station', 'date'])
h25 = H[H.date.dt.year == 2025].copy()
h25['v'] = h25[BINS].sum(axis=1, min_count=1)
d = h25.pivot_table(index=['station', 'date'], columns='direction', values='v', aggfunc='sum')
cmp = d.join(sd25[['boarding', 'alighting']], how='outer')
bad = cmp[(cmp['승차'].fillna(-1) != cmp.boarding.fillna(-1)) | (cmp['하차'].fillna(-1) != cmp.alighting.fillna(-1))]
P(f'2025 대조: 역-일 {len(cmp):,}개, 승차·하차 불일치 {len(bad)}개 (station_daily 2025 {len(sd25):,}행)')

# ---- 2) 53개 역, 방향별 열 + total
H = H[H.station.isin(S53)].copy()
key = ['station', 'date', 'time_bin']


def one_dir(io, name):
    x = H[H.direction == io].melt(id_vars=['station', 'date', 'split', 'flag_23plus_merged', 'flag_one_side_zero_set_nan'],
                                  value_vars=BINS, var_name='time_bin', value_name=name)
    return x


b_, a_ = one_dir('승차', 'boarding'), one_dir('하차', 'alighting')
w = b_.merge(a_[key + ['alighting', 'flag_one_side_zero_set_nan']], on=key, how='outer', suffixes=('', '_h'))
assert w.duplicated(key).sum() == 0
assert w.split.notna().all() and w.boarding.notna().sum() > 0
w['flag_one_side_zero'] = np.maximum(w.flag_one_side_zero_set_nan.fillna(0), w.flag_one_side_zero_set_nan_h.fillna(0)).astype(int)
w = w.drop(columns=['flag_one_side_zero_set_nan', 'flag_one_side_zero_set_nan_h'])
w['total'] = w.boarding + w.alighting                       # 한쪽이라도 NaN이면 NaN
# 2021: h23_24에 24시 이후가 합쳐져 있고 after_24는 전부 NaN -> after_24 행은 지하철 자료가 없으므로 뺌
w = w[~((w.flag_23plus_merged == 1) & (w.time_bin == 'after_24'))].copy()
P(f'53개 역 지하철 시간대: {len(w):,}행, 역 {w.station.nunique()}개')

# ---- 3) 날씨: 날짜별 배정 AWS
M = pd.read_csv('data/processed/station_aws_map.csv', parse_dates=['시작일', '종료일'])
days = pd.DataFrame({'date': pd.date_range('2014-01-01', '2025-12-31')})
rows = []
for s, g in M.groupby('역'):
    g = g.sort_values('시작일').reset_index(drop=True)
    for i, r in g.iterrows():
        x = days[(days.date >= r.시작일) & (days.date <= r.종료일)].copy()
        x['station'] = s
        x['aws_id'], x['aws_dist_km'] = r.aws_id, r.거리_km
        x['aws_switch'] = 0
        if i > 0 and g.aws_id[i - 1] != r.aws_id:           # 배정된 지점이 바뀐 첫날 (같은 지점의 위치 이동은 표시하지 않음)
            x.loc[x.date == r.시작일, 'aws_switch'] = 1
        rows.append(x)
A = pd.concat(rows, ignore_index=True)
assert A.duplicated(['station', 'date']).sum() == 0 and len(A) == 53 * 4383, len(A)

Wx = pd.read_csv('data/raw/teammate_hourly/weather_hourbin_aws.csv', encoding='utf-8-sig', parse_dates=['date'])
Wx = Wx.drop(columns='aws_name')
# 2021년(flag_23plus_merged=1): h23_24 + after_24를 합침 (강수 합, 기온 평균, ASOS 표시는 하나라도 1이면 1)
a = Wx[Wx.time_bin == 'h23_24'].set_index(['aws_id', 'date'])
b = Wx[Wx.time_bin == 'after_24'].set_index(['aws_id', 'date']).reindex(a.index)
mg = a.copy()
mg['rain_mm'] = a.rain_mm + b.rain_mm
mg['temp'] = (a.temp + b.temp) / 2
mg['temp_asos'] = np.maximum(a.temp_asos, b.temp_asos)
mg['rain_asos'] = np.maximum(a.rain_asos, b.rain_asos)
mg = mg.reset_index()
mg['merged_23_24'] = 1
Wx['merged_23_24'] = 0

X = w.merge(A, on=['station', 'date'], how='left')
X = X.merge(Wx[['aws_id', 'date', 'time_bin', 'temp', 'rain_mm', 'temp_asos', 'rain_asos']], on=['aws_id', 'date', 'time_bin'], how='left')
m21 = (X.flag_23plus_merged == 1) & (X.time_bin == 'h23_24')
repl = X.loc[m21, ['aws_id', 'date']].merge(mg[['aws_id', 'date', 'temp', 'rain_mm', 'temp_asos', 'rain_asos']], on=['aws_id', 'date'], how='left')
for c in ['temp', 'rain_mm', 'temp_asos', 'rain_asos']:
    X.loc[m21, c] = repl[c].values
assert len(X) == len(w)

# ---- 4) 날짜 단위 변수
D = pd.read_csv('data/processed/model_input_53stations.csv.gz', parse_dates=['date'], low_memory=False)
dcols = ['day_of_week', 'is_weekend', 'group', 'type_kr', 'holiday', 'labor_day', 'myeongjeol_pm2', 'covid', 'mers', 'strike', 'rally_cityhall',
         'alert_unknown', 'mask_nowon', 'mask_chungmuro', 'fare_2015', 'fare_2023', 'fare_2025', 'climate_card', 'summer_vacation',
         'sillim_line', 'sinbundang_ext', 'uisin_line', 'line9_phase2', 'ddp_open', 'lotte_world_mall',
         'alert_heat', 'alert_cold', 'alert_rain', 'alert_snow', 'any_alert']
X = X.merge(D[['station', 'date'] + dcols], on=['station', 'date'], how='left')
assert len(X) == len(w)

X['time_bin'] = pd.Categorical(X.time_bin, BINS, ordered=True)
cols = ['station', 'date', 'time_bin', 'split', 'boarding', 'alighting', 'total', 'flag_one_side_zero', 'flag_23plus_merged',
        'aws_id', 'aws_dist_km', 'aws_switch', 'temp', 'rain_mm', 'temp_asos', 'rain_asos'] + dcols
X = X[cols].sort_values(['station', 'date', 'time_bin']).reset_index(drop=True)
for c in ['aws_id', 'temp_asos', 'rain_asos', 'aws_switch', 'flag_one_side_zero']:
    X[c] = X[c].astype('Int64')
out = X.copy()
out['date'] = out.date.dt.date
out.to_csv('data/processed/model_input_53_hourly.csv.gz', index=False, encoding='utf-8-sig', compression='gzip')

# ---- 5) 보고용 점검
P(f'\n== model_input_53_hourly: {X.shape[0]:,}행 x {X.shape[1]}열, 역 {X.station.nunique()}개, {X.date.min().date()}~{X.date.max().date()}')
P(X.split.value_counts().to_dict(), '| time_bin별 행수 최소/최대', X.groupby('time_bin', observed=True).size().min(), X.groupby('time_bin', observed=True).size().max())
P('\n== 변수별 결측 비율(%)')
P((X.isna().mean() * 100).round(3).to_string())
P('\n== 역별 ASOS 대체 비율(%)')
asos = X.groupby('station').agg(temp_asos=('temp_asos', 'mean'), rain_asos=('rain_asos', 'mean'), 행수=('temp', 'size'))
asos[['temp_asos', 'rain_asos']] *= 100
P(asos.round(2).sort_values('rain_asos', ascending=False).to_string())
P('\n전체 ASOS 대체 비율(%):', (X[['temp_asos', 'rain_asos']].mean() * 100).round(3).to_dict())
P('aws_switch=1 역-일:', int(X.drop_duplicates(['station', 'date']).aws_switch.sum()))
Path('data/processed/hourly_checks.txt').write_text('\n'.join(log), encoding='utf-8')
