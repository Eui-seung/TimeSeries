"""EDA: 서울 AWS 전 지점 날씨(step11 산출물). 역은 지정하지 않음. 자료가 있는 해만 씀(2025년을 받으면 다시 실행).

- (1) 결측: 지점 × 연월별 강수 시간대 결측 비율 → 쓰기 어려운 지점·기간 확인
- (2) AWS vs ASOS 108: 지점별 일 평균기온 차이, 비 온 날의 일강수 차이 → 지역 날씨가 서울 대표값과 얼마나 다른가
- (3) 시간대 × 월: 평균 기온, 비 온 시간대 비율(전 지점 평균) → 지하철 시간대별로 날씨가 어떻게 다른가
- (4) 지점 간 강수 상관(시간대 단위 vs 일 단위), 한 곳에 비가 올 때 다른 지점도 비가 오는 비율
산출물: figures/fig_eda_aws_*.png, data/processed/eda_weather_aws_*.csv. 그림 텍스트는 영어.
실행: python scripts/eda_weather_aws.py
"""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]      # 저장소 루트
PROC = ROOT / 'data' / 'processed'
FIG = ROOT / 'figures'

INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
BLUE, GRAY = '#2a78d6', '#8a8a85'
WET = 0.5                     # 시간대 강수 '비 옴' 기준(mm, AWS 분해능)
RAIN_DAY, DRY_DAY = 10, 1     # 일강수 '비 온 날' ≥10 mm, '마른 날' <1 mm
MONTHS = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']

AWS_EN = {400: 'Gangnam', 401: 'Seocho', 402: 'Gangdong', 403: 'Songpa', 404: 'Gangseo', 405: 'Yangcheon',
          406: 'Dobong', 407: 'Nowon', 408: 'Dongdaemun', 409: 'Jungnang', 410: 'KMA HQ', 411: 'Mapo',
          412: 'Seodaemun', 413: 'Gwangjin', 414: 'Seongbuk', 415: 'Yongsan', 416: 'Eunpyeong', 417: 'Geumcheon',
          418: 'Hangang', 419: 'Jung-gu', 421: 'Seongdong', 423: 'Guro', 424: 'Gangbuk', 425: 'Namhyeon',
          509: 'Gwanak', 510: 'Yeongdeungpo', 889: 'Hyeonchungwon'}


def en(aid):
    return f'{AWS_EN.get(aid, "AWS")} ({aid})'


def style(ax):
    ax.set_facecolor(SURF)
    ax.tick_params(length=0, labelsize=8.5, colors=INK2)
    for sp in ax.spines.values():
        sp.set_visible(False)


def colorbar(fig, im, ax, label=''):
    cb = fig.colorbar(im, ax=ax, shrink=0.6)
    cb.outline.set_visible(False)
    cb.ax.tick_params(length=0, labelsize=8, colors=INK2)
    cb.set_label(label, color=INK2, fontsize=9)


def load():
    hb = pd.read_csv(PROC / 'weather_hourbin_aws.csv', parse_dates=['date'])
    dw = pd.read_csv(PROC / 'weather_daily_aws.csv', parse_dates=['date'])
    have = dw.groupby(dw.date.dt.year).temp_mean.apply(lambda s: s.notna().any())
    years = have[have].index.tolist()
    hb, dw = hb[hb.date.dt.year.isin(years)].copy(), dw[dw.date.dt.year.isin(years)].copy()
    # ASOS로 채운 값은 빼고 AWS 원래 값만 봄(결측·ASOS 비교·지점 간 상관이 채운 값에 오염되지 않게).
    # 일별은 ASOS로 채운 시간이 하나라도 있는 날을 뺌
    if 'temp_asos' in hb:
        hb.loc[hb.temp_asos == 1, 'temp'] = np.nan
        hb.loc[hb.rain_asos == 1, 'rain_mm'] = np.nan
        dw.loc[dw.temp_asos_hours > 0, ['temp_mean', 'tmax', 'tmin']] = np.nan
        dw.loc[dw.rain_asos_hours > 0, 'rain_mm'] = np.nan
        print('ASOS로 채운 칸 제외: 시간대 기온', int(hb.temp.isna().sum()), '강수', int(hb.rain_mm.isna().sum()),
              '| 일별 기온', int(dw.temp_mean.isna().sum()), '강수', int(dw.rain_mm.isna().sum()))
    asos = pd.read_csv(PROC / 'weather_daily.csv', parse_dates=['date'])[['date', 'temp_mean', 'rain_mm']]
    print('사용 연도:', years, '| 지점', hb.aws_id.nunique(), '개')
    return hb, dw, asos, years


# ---------------------------------------------------------------- (1) 결측
def missing(hb, years):
    ym = hb.date.dt.to_period('M')
    m = hb.rain_mm.isna().groupby([hb.aws_id, ym]).mean().unstack() * 100
    t = hb.temp.isna().groupby(hb.aws_id).mean() * 100
    tab = pd.DataFrame({'aws_name': hb.groupby('aws_id').aws_name.first(), 'nan_temp_bins_pct': t.round(2),
                        'nan_rain_bins_pct': (hb.rain_mm.isna().groupby(hb.aws_id).mean() * 100).round(2),
                        'months_rain_nan_over_10pct': (m > 10).sum(axis=1)}).reset_index()
    tab.to_csv(PROC / 'eda_weather_aws_missing.csv', index=False, encoding='utf-8-sig')

    fig, ax = plt.subplots(figsize=(14, 7.5), facecolor=SURF)
    style(ax)
    im = ax.imshow(m.values, aspect='auto', cmap='Blues', vmin=0, vmax=max(10, np.nanmax(m.values)))
    ax.set_yticks(range(len(m)), [en(i) for i in m.index])
    xt = [i for i, p in enumerate(m.columns) if p.month in (1, 7)]
    ax.set_xticks(xt, [str(m.columns[i]) for i in xt])
    ax.set_title(f'Share of subway time bins with missing rainfall (%), by AWS station and month, {years[0]}–{years[-1]}',
                 loc='left', fontsize=12, color=INK)
    colorbar(fig, im, ax, '%')
    fig.tight_layout()
    fig.savefig(FIG / 'fig_eda_aws_missing.png', dpi=150)
    plt.close(fig)
    return tab


# ---------------------------------------------------------------- (2) AWS vs ASOS
def vs_asos(dw, asos, years):
    a = dw.merge(asos, on='date', suffixes=('', '_asos'))
    a['dtemp'] = a.temp_mean - a.temp_mean_asos
    a['drain'] = a.rain_mm - a.rain_mm_asos
    wet = a[(a.rain_mm >= DRY_DAY) | (a.rain_mm_asos >= DRY_DAY)]
    rows = []
    for aid, x in a.groupby('aws_id'):
        w = wet[wet.aws_id == aid]
        ok = x.dropna(subset=['rain_mm', 'rain_mm_asos'])
        rows.append({'aws_id': aid, 'aws_name': x.aws_name.iloc[0],
                     'temp_corr': round(x.temp_mean.corr(x.temp_mean_asos), 4), 'temp_diff_mean': round(x.dtemp.mean(), 2),
                     'temp_diff_absmean': round(x.dtemp.abs().mean(), 2),
                     'rain_corr': round(ok.rain_mm.corr(ok.rain_mm_asos), 3),
                     'rain_absdiff_wetdays_mean': round(w.drain.abs().mean(), 2),
                     'days_aws10_asos_lt1': int(((ok.rain_mm >= RAIN_DAY) & (ok.rain_mm_asos < DRY_DAY)).sum()),
                     'days_asos10_aws_lt1': int(((ok.rain_mm_asos >= RAIN_DAY) & (ok.rain_mm < DRY_DAY)).sum()),
                     'days_both10': int(((ok.rain_mm >= RAIN_DAY) & (ok.rain_mm_asos >= RAIN_DAY)).sum())})
    tab = pd.DataFrame(rows)
    tab.to_csv(PROC / 'eda_weather_aws_vs_asos.csv', index=False, encoding='utf-8-sig')

    order = tab.sort_values('temp_diff_mean').aws_id.tolist()
    fig, axes = plt.subplots(1, 2, figsize=(14, 9), facecolor=SURF, sharey=True)
    for ax, col, data, title, xl in [
            (axes[0], 'dtemp', a, '(a) Daily mean temperature: AWS − ASOS 108', '°C'),
            (axes[1], 'drain', wet, f'(b) Daily rainfall on wet days (either ≥{DRY_DAY} mm): AWS − ASOS 108', 'mm')]:
        style(ax)
        ax.grid(axis='x', color=GRID, lw=1)
        ax.set_axisbelow(True)
        vals = [data.loc[data.aws_id == i, col].dropna().values for i in order]
        ax.boxplot(vals, vert=False, widths=0.55, showfliers=True, patch_artist=True,
                   boxprops=dict(facecolor='#d5e4f7', edgecolor=BLUE, lw=1.2), medianprops=dict(color=INK, lw=2),
                   whiskerprops=dict(color=BLUE), capprops=dict(color=BLUE),
                   flierprops=dict(marker='o', ms=2.5, mfc=GRAY, mec='none', alpha=0.4))
        ax.axvline(0, color=INK2, lw=1)
        ax.set_title(title, loc='left', fontsize=11, color=INK)
        ax.set_xlabel(xl, color=INK2)
    axes[1].set_xlim(-50, 50)
    axes[0].set_yticks(range(1, len(order) + 1), [en(i) for i in order])
    fig.suptitle(f'AWS stations vs Seoul ASOS 108 (sorted by mean temperature difference), {years[0]}–{years[-1]}',
                 x=0.01, ha='left', fontsize=13, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / 'fig_eda_aws_vs_asos.png', dpi=150)
    plt.close(fig)
    return tab


# ---------------------------------------------------------------- (3) 시간대 × 월
def hourbin_month(hb, years):
    u = hb.assign(month=hb.date.dt.month)
    bins = list(dict.fromkeys(hb.time_bin))
    temp = u.pivot_table(index='time_bin', columns='month', values='temp', aggfunc='mean').reindex(bins)
    wetp = (u.dropna(subset=['rain_mm']).assign(wet=lambda x: (x.rain_mm >= WET) * 100)
            .pivot_table(index='time_bin', columns='month', values='wet', aggfunc='mean').reindex(bins))
    pd.concat({'temp_mean': temp, 'wet_pct': wetp}).round(2).to_csv(PROC / 'eda_weather_aws_hourbin_month.csv', encoding='utf-8-sig')

    labels = ['05–06' if b == 'before_06' else '00–01 (+1d)' if b == 'after_24' else b[1:].replace('_', '–') for b in bins]
    fig, axes = plt.subplots(1, 2, figsize=(14, 8), facecolor=SURF)
    for ax, m, cmap, title, cl in [(axes[0], temp, 'Oranges', '(a) Mean temperature', '°C'),
                                   (axes[1], wetp, 'Blues', f'(b) Share of time bins with rain ≥{WET} mm', '%')]:
        style(ax)
        im = ax.imshow(m.values, aspect='auto', cmap=cmap)
        lo, hi = np.nanmin(m.values), np.nanmax(m.values)
        for i in range(m.shape[0]):
            for j in range(m.shape[1]):
                v = m.values[i, j]
                ax.text(j, i, f'{v:.0f}', ha='center', va='center', fontsize=7,
                        color='white' if (v - lo) / (hi - lo) > 0.6 else INK)
        ax.set_xticks(range(12), MONTHS)
        ax.set_yticks(range(len(bins)), labels)
        ax.set_title(title, loc='left', fontsize=11, color=INK)
        colorbar(fig, im, ax, cl)
    axes[0].set_ylabel('Subway time bin', color=INK2)
    fig.suptitle(f'Weather by subway time bin and month, mean of {hb.aws_id.nunique()} AWS stations, {years[0]}–{years[-1]}',
                 x=0.01, ha='left', fontsize=13, color=INK)
    fig.tight_layout()
    fig.savefig(FIG / 'fig_eda_aws_hourbin_month.png', dpi=150)
    plt.close(fig)
    return temp, wetp


# ---------------------------------------------------------------- (4) 지점 간 강수
def spatial(hb, dw, years):
    hw = hb.pivot_table(index=['date', 'time_bin'], columns='aws_id', values='rain_mm', observed=True)
    dd = dw.pivot(index='date', columns='aws_id', values='rain_mm')
    ids = list(hw.columns)
    ch, cd = hw.corr(), dd[ids].corr()
    # 한 지점 이상 비(≥0.5 mm)인 시간대에서 비가 온 지점의 비율 (모든 지점 값이 있는 시간대만)
    full = hw.dropna()
    anyw = full[(full >= WET).any(axis=1)]
    share = (anyw >= WET).mean(axis=1)
    heavy = full[(full >= 10).any(axis=1)]
    off = lambda c: c.values[np.triu_indices(len(ids), 1)]
    summ = {'hourbin_corr_mean': off(ch).mean(), 'hourbin_corr_min': off(ch).min(),
            'daily_corr_mean': off(cd).mean(), 'daily_corr_min': off(cd).min(),
            'bins_all_stations_present': len(full), 'wet_bins_any_station': len(anyw),
            'wet_bins_all_stations_wet_pct': (share == 1).mean() * 100,
            'wet_bins_mean_share_stations_wet_pct': share.mean() * 100,
            'heavy10_bins_any_station': len(heavy),
            'heavy10_bins_some_station_dry_pct': ((heavy < WET).any(axis=1)).mean() * 100}
    pd.concat({'hourbin': ch, 'daily': cd}).round(3).to_csv(PROC / 'eda_weather_aws_rain_corr.csv', encoding='utf-8-sig')
    pd.Series(summ).round(3).to_csv(PROC / 'eda_weather_aws_rain_spatial.csv', header=['value'], encoding='utf-8-sig')

    # 순서: 일 단위 상관의 계층 군집 순서 대신, 시간대 상관 평균이 높은 순
    order = ch.mean().sort_values(ascending=False).index.tolist()
    fig, axes = plt.subplots(1, 2, figsize=(16, 8.6), facecolor=SURF, gridspec_kw=dict(wspace=0.05))
    for ax, c, title in [(axes[0], ch, '(a) By subway time bin (hourly)'), (axes[1], cd, '(b) By day')]:
        style(ax)
        im = ax.imshow(c.loc[order, order].values, cmap='Blues', vmin=0, vmax=1)
        ax.set_xticks(range(len(order)), [en(i) for i in order], rotation=90, fontsize=7.5)
        ax.set_yticks(range(len(order)), [en(i) for i in order] if ax is axes[0] else [], fontsize=7.5)
        ax.set_title(title, loc='left', fontsize=11, color=INK)
    colorbar(fig, im, list(axes), 'Pearson r')
    fig.suptitle(f'Rainfall correlation between AWS stations, {years[0]}–{years[-1]}  '
                 f'(mean r: time bin {summ["hourbin_corr_mean"]:.2f}, daily {summ["daily_corr_mean"]:.2f})',
                 x=0.1, y=0.84, ha='left', fontsize=13, color=INK)
    fig.savefig(FIG / 'fig_eda_aws_rain_corr.png', dpi=150, bbox_inches='tight')
    plt.close(fig)
    return summ


if __name__ == '__main__':
    FIG.mkdir(parents=True, exist_ok=True)
    pd.set_option('display.width', 250)
    hb, dw, asos, years = load()
    mt = missing(hb, years)
    print('\n(1) 결측 많은 지점(강수 시간대 결측 % 상위 5)\n', mt.sort_values('nan_rain_bins_pct', ascending=False).head(5).to_string(index=False))
    va = vs_asos(dw, asos, years)
    print('\n(2) AWS vs ASOS 108\n', va.to_string(index=False))
    temp, wetp = hourbin_month(hb, years)
    print('\n(3) 비 온 시간대 비율(%) 최고 칸:', wetp.stack().idxmax(), round(wetp.stack().max(), 1),
          '| 월 평균: 7월', round(wetp[7].mean(), 1), '/ 1월', round(wetp[1].mean(), 1))
    print('    7월 시간대별 비 비율:', wetp[7].round(1).to_dict())
    print('    1월 기온 최저/최고 시간대:', temp[1].idxmin(), round(temp[1].min(), 1), '/', temp[1].idxmax(), round(temp[1].max(), 1))
    print('\n(4) 지점 간 강수', {k: round(v, 3) for k, v in spatial(hb, dw, years).items()})
