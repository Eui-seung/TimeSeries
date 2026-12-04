"""11단계: 기상청 방재기상관측(AWS) 시간자료 -> 서울 AWS 27개 지점의 지하철 시간대·일별 날씨 (2014~2025, 기온·강수량).

역은 지정하지 않음(역 수를 늘릴 때 역 -> 지점 대응은 따로 붙임). 지하철 전처리(station_date_hour)의 날짜·시간대 기준에 맞춤:
  지점 × 날짜 × 20개 시간대 (before_06=05~06, h06_07 … h23_24, after_24=다음 날 00~01)

- 입력: rawdata/aws/OBS_AWS_TIM_*.csv / *.xls (기상자료개방포털 AWS 시간자료, cp949. .xls는 실제로 탭 구분 텍스트).
  파일을 나누는 방식은 상관없고, 완전히 같은 행은 한 번만 씀(같은 해를 두 번 받은 경우)
- 제외 지점: 북악산(422). 산 정상 지점이고 2018년까지만 자료가 있어(2019년부터 없음) 빼고 27개 지점만 씀
- 기상청 시간자료의 뜻: 일시 t의 강수량 = (t-1시 ~ t시) 1시간 누적, 기온 = t시 정시 값. 그래서 시간대 [s, e)는
    rain_mm = e시 행의 강수량,  temp = s시·e시 기온의 평균(한쪽만 있으면 그 값)
  예: h08_09 -> 강수 09시 행, 기온 08·09시 평균 / after_24(날짜 D) -> 강수 D+1일 01시 행, 기온 D+1일 00·01시 평균
- 강수량: AWS 자료는 강수 없음을 0으로 적고 빈칸이 따로 있어 빈칸은 결측(NaN)으로 둠
  (step8의 ASOS 처리는 빈칸=0이라 기준이 다름). 행 자체가 없는 시각도 NaN
- 결측 채우기: AWS 값이 빈 시각(행 없음 포함)은 같은 시각의 ASOS 108(서울) 시간자료로 채움.
  입력 rawdata/asos/OBS_ASOS_TIM_*.csv(step8과 같은 원본). ASOS 강수 빈칸은 step8과 같이 0.
  채운 칸 표시: 시간대 temp_asos(시작·끝 시각 기온 중 하나라도 ASOS)=1, rain_asos=1. ASOS도 빈 시각은 NaN으로 남음.
  ASOS 파일이 없으면 채우지 않고 진행(표시 열은 0)
- 일별: step8(weather_daily.csv)과 같이 달력 날짜(일시 00~23시 행)로 묶음. 기온 시간 수 20 미만이면
  일별 기온 NaN, 강수 시간 수 20 미만이면 일별 강수 NaN (시간 수는 ASOS로 채운 시간 포함)
- 2021년 지하철 자료는 h23_24에 24시 이후가 합쳐져 있음(flag_23plus_merged). 날씨는 두 구간을 따로 둠
- 적설은 AWS 대부분 지점에 없어 다루지 않음(필요하면 weather_daily.csv의 ASOS 108 값 사용)
- 산출물(data/processed/):
    weather_hourbin_aws.csv  aws_id, aws_name, date, time_bin, temp, rain_mm, temp_asos, rain_asos
                             (지점 × 날짜 × 20시간대, 긴 형식)
    weather_daily_aws.csv    aws_id, aws_name, date, temp_mean, tmax, tmin, rain_mm, temp_hours, rain_hours,
                             temp_asos_hours, rain_asos_hours
    weather_aws_stations.csv 지점 목록(번호, 이름, 첫·마지막 시각, 행 수)
    weather_aws_check.csv    지점 × 연도 빈틈 점검표

실행: python scripts/step11_weather_aws.py
"""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]      # 저장소 루트
RAW = ROOT / 'rawdata'
PROC = ROOT / 'data' / 'processed'

AWS = RAW / 'aws'
ASOS, ASOS_STATION = RAW / 'asos', 108
START, END = '2014-01-01', '2025-12-31'
MIN_HOURS = 20
EXCLUDE = {422: '북악산'}      # 산 정상, 2018년까지만 있음

# station_date_hour의 20개 시간대: (이름, 시작 시, 끝 시) — 시는 그 날짜 0시 기준(24·25 = 다음 날 0·1시)
TIME_BINS = ([('before_06', 5, 6)] + [(f'h{h:02d}_{h + 1:02d}', h, h + 1) for h in range(6, 24)]
             + [('after_24', 24, 25)])


def read_csv_any(f):
    sep = '\t' if f.suffix == '.xls' else ','
    for enc in ('cp949', 'utf-8-sig'):
        try:
            return pd.read_csv(f, encoding=enc, sep=sep)
        except UnicodeDecodeError:
            continue
    raise ValueError(f'인코딩을 알 수 없음: {f}')


def pick(cols, prefix):
    """'기온(°C)'처럼 단위가 붙은 열을 앞부분으로 찾음 (QC플래그 열 제외)."""
    hits = [c for c in cols if c.startswith(prefix) and 'QC' not in c]
    if len(hits) != 1:
        raise KeyError(f"'{prefix}' 열을 하나로 특정하지 못함: {hits} / 전체 열: {list(cols)}")
    return hits[0]


def load_raw():
    fs = sorted(f for f in AWS.glob('OBS_AWS_TIM_*') if f.suffix in ('.csv', '.xls'))
    if not fs:
        raise FileNotFoundError(f'{AWS}에 OBS_AWS_TIM_* 파일이 없음')
    parts = []
    for f in fs:
        d = read_csv_any(f)
        d.columns = [str(c).strip() for c in d.columns]
        parts.append(pd.DataFrame({'aws_id': d['지점'].astype(int), 'aws_name': d['지점명'].astype(str).str.strip(),
                                   'datetime': pd.to_datetime(d['일시']),
                                   'temp': pd.to_numeric(d[pick(d.columns, '기온')], errors='coerce'),
                                   'rain_mm': pd.to_numeric(d[pick(d.columns, '강수량')], errors='coerce')}))
    w = pd.concat(parts, ignore_index=True)
    n0 = len(w)
    w = w[(w.datetime >= START) & (w.datetime <= pd.Timestamp(END) + pd.Timedelta(hours=25))]   # after_24용 다음 날 01시까지
    w = w[~w.aws_id.isin(EXCLUDE)]
    w = w.drop_duplicates()                                    # 같은 해를 두 번 받은 경우
    dup = w.duplicated(['aws_id', 'datetime']).sum()
    if dup:
        raise ValueError(f'같은 지점·시각에 값이 다른 행 {dup}건')
    multi = w.groupby('aws_id').aws_name.nunique()
    if (multi > 1).any():
        print('주의: 지점명이 바뀐 지점', w[w.aws_id.isin(multi[multi > 1].index)].groupby('aws_id').aws_name.unique().to_dict())
    print(f'파일 {len(fs)}개, 읽은 행 {n0}, 중복 제거 후 행 {len(w)}, 지점 {w.aws_id.nunique()}개')
    print('연도별 행 수:', w.datetime.dt.year.value_counts().sort_index().to_dict())
    return w


def station_list(w):
    s = w.sort_values('datetime').groupby('aws_id').agg(aws_name=('aws_name', 'last'), first=('datetime', 'min'),
                                                       last=('datetime', 'max'), rows=('datetime', 'size'))
    return s.reset_index()


def load_asos():
    """ASOS 108 시간자료(채우기용). step8과 같은 원본·기준: 지점 108만, 행이 있는 시각의 강수 빈칸 = 0."""
    fs = sorted(ASOS.glob('OBS_ASOS_TIM_*.csv'))
    if not fs:
        print(f'주의: {ASOS}에 OBS_ASOS_TIM_*.csv가 없어 결측을 채우지 않음')
        return None
    a = pd.concat([pd.read_csv(f, encoding='cp949') for f in fs], ignore_index=True)
    a = a[a['지점'] == ASOS_STATION]
    a = pd.DataFrame({'datetime': pd.to_datetime(a['일시']),
                      'temp': pd.to_numeric(a['기온(°C)'], errors='coerce'),
                      'rain_mm': pd.to_numeric(a['강수량(mm)'], errors='coerce').fillna(0)})
    a = a[(a.datetime >= START) & (a.datetime <= pd.Timestamp(END) + pd.Timedelta(hours=25))].drop_duplicates()
    if a.datetime.duplicated().any():
        raise ValueError('ASOS: 같은 시각에 값이 다른 행이 있음')
    print(f'ASOS {ASOS_STATION} 파일 {len(fs)}개, {START}~ 행 {len(a)}')
    return a.set_index('datetime')


def full_hourly(w, asos):
    """지점별 연속 시각(START 00시 ~ END 다음 날 01시) 시간자료. 행이 없는 시각 = NaN.
    asos가 있으면 AWS 값이 빈 시각을 같은 시각의 ASOS 108 값으로 채우고 temp_asos/rain_asos=1로 표시."""
    full = pd.date_range(START, pd.Timestamp(END) + pd.Timedelta(hours=25), freq='h', name='datetime')
    out = {}
    for aid, x in w.groupby('aws_id'):
        x = x.set_index('datetime')[['temp', 'rain_mm']].reindex(full)
        for c in ('temp', 'rain_mm'):
            flag = 'temp_asos' if c == 'temp' else 'rain_asos'
            if asos is None:
                x[flag] = 0
                continue
            fill = x[c].isna() & asos[c].reindex(full).notna()
            x.loc[fill, c] = asos[c].reindex(full)[fill]
            x[flag] = fill.astype(int)
        out[aid] = x
    return out


def to_hourbin(hourly, names):
    dates = pd.date_range(START, END, name='date')
    rows = []
    for aid, x in hourly.items():
        for name, s, e in TIME_BINS:
            ts = dates + pd.Timedelta(hours=s)
            te = dates + pd.Timedelta(hours=e)
            t = pd.concat([x.temp.reindex(ts).reset_index(drop=True),          # 한쪽만 있으면 그 값
                           x.temp.reindex(te).reset_index(drop=True)], axis=1).mean(axis=1).values
            tf = np.maximum(x.temp_asos.reindex(ts).fillna(0).values, x.temp_asos.reindex(te).fillna(0).values)
            rows.append(pd.DataFrame({'aws_id': aid, 'aws_name': names[aid], 'date': dates, 'time_bin': name,
                                      'temp': t, 'rain_mm': x.rain_mm.reindex(te).values,
                                      'temp_asos': tf.astype(int),
                                      'rain_asos': x.rain_asos.reindex(te).fillna(0).astype(int).values}))
    h = pd.concat(rows, ignore_index=True)
    h['time_bin'] = pd.Categorical(h.time_bin, [b[0] for b in TIME_BINS], ordered=True)
    return h.sort_values(['aws_id', 'date', 'time_bin']).reset_index(drop=True)


def to_daily(hourly, names):
    out = []
    for aid, x in hourly.items():
        x = x.loc[START:f'{END} 23:00']
        g = x.groupby(x.index.normalize())
        d = pd.DataFrame({'temp_mean': g.temp.mean(), 'tmax': g.temp.max(), 'tmin': g.temp.min(),
                          'rain_mm': g.rain_mm.sum(min_count=1),
                          'temp_hours': g.temp.count(), 'rain_hours': g.rain_mm.count(),
                          'temp_asos_hours': g.temp_asos.sum(), 'rain_asos_hours': g.rain_asos.sum()})
        d.loc[d.temp_hours < MIN_HOURS, ['temp_mean', 'tmax', 'tmin']] = np.nan
        d.loc[d.rain_hours < MIN_HOURS, 'rain_mm'] = np.nan
        out.append(d.rename_axis('date').reset_index().assign(aws_id=aid, aws_name=names[aid]))
    d = pd.concat(out, ignore_index=True)
    return d[['aws_id', 'aws_name', 'date', 'temp_mean', 'tmax', 'tmin', 'rain_mm', 'temp_hours', 'rain_hours',
              'temp_asos_hours', 'rain_asos_hours']]


def check(hourly, hb, d):
    """지점 × 연도: ASOS로 채운 시각 수, 채운 뒤에도 기온·강수가 빈 시각 수, 시간대 값이 빈 칸 수, 일별 값이 NaN인 날 수."""
    rows = []
    for aid, x in hourly.items():
        x = x.loc[START:f'{END} 23:00']
        hba, da = hb[hb.aws_id == aid], d[d.aws_id == aid]
        for y in range(pd.Timestamp(START).year, pd.Timestamp(END).year + 1):
            xy, hy, dy = x.loc[str(y)], hba[hba.date.dt.year == y], da[da.date.dt.year == y]
            rows.append({'aws_id': aid, 'year': y, 'hours': len(xy),
                         'asos_temp_hours': int(xy.temp_asos.sum()), 'asos_rain_hours': int(xy.rain_asos.sum()),
                         'blank_temp_hours': int(xy.temp.isna().sum()), 'blank_rain_hours': int(xy.rain_mm.isna().sum()),
                         'bin_cells': len(hy), 'nan_temp_bins': int(hy.temp.isna().sum()),
                         'nan_rain_bins': int(hy.rain_mm.isna().sum()),
                         'days_nan_temp': int(dy.temp_mean.isna().sum()), 'days_nan_rain': int(dy.rain_mm.isna().sum())})
    return pd.DataFrame(rows)


if __name__ == '__main__':
    PROC.mkdir(parents=True, exist_ok=True)
    pd.set_option('display.width', 250)
    w = load_raw()
    stl = station_list(w)
    names = stl.set_index('aws_id').aws_name.to_dict()
    hourly = full_hourly(w, load_asos())
    hb = to_hourbin(hourly, names)
    d = to_daily(hourly, names)
    chk = check(hourly, hb, d)
    hb.to_csv(PROC / 'weather_hourbin_aws.csv', index=False, encoding='utf-8-sig', float_format='%.2f')
    d.to_csv(PROC / 'weather_daily_aws.csv', index=False, encoding='utf-8-sig', float_format='%.4f')
    stl.to_csv(PROC / 'weather_aws_stations.csv', index=False, encoding='utf-8-sig')
    chk.to_csv(PROC / 'weather_aws_check.csv', index=False, encoding='utf-8-sig')
    print(stl.to_string(index=False))
    y = chk.groupby('year')[['asos_temp_hours', 'asos_rain_hours', 'blank_temp_hours', 'blank_rain_hours',
                             'nan_rain_bins', 'days_nan_temp', 'days_nan_rain']].sum()
    print('\n연도별 합계(전 지점):\n', y.to_string())
    print('\n시간대', hb.shape, '| 일별', d.shape)
