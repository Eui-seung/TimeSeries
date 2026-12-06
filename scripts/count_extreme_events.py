"""극한기후 이벤트 수 세기 (53개 역 x 이벤트 종류 x 단계)

기상청 특보 기준을 '관측값'에 적용해 역별 이벤트(에피소드)를 센다.
- 폭염: 역에 배정된 AWS의 일 최고기온(24시간, weather_daily_aws.csv)
    주의보 = 33도 이상 2일 이상 연속, 경보 = 35도 이상 2일 이상 연속
    중대경보 = 최고기온 39도 이상 또는 체감온도 38도 이상(체감온도는 ASOS 108 서울 전체, 5~9월만 있음)
- 호우: 역에 배정된 AWS의 시간 강수(weather_hourbin_aws.zip)로 3시간·12시간 누적
    주의보 = 3h >= 60mm 또는 12h >= 110mm, 경보 = 3h >= 90mm 또는 12h >= 180mm
    시간 자료는 운행 시간대(05~01시)만 있어 02~05시 4시간이 비어 있다 -> 0으로 두므로 누적은 하한값
    기준을 넘는 시각끼리 12시간 이하로 떨어져 있으면 한 에피소드로 합친다
- 한파: 역에 배정된 AWS의 일 최저기온(24시간)
    주의보 = (a) 최저기온이 전날보다 10도 이상 하강 & 3도 이하 & 평년보다 3도 이상 낮음
             또는 (b) -12도 이하 2일 이상 연속
    평년 = 같은 AWS의 2014~2023 같은 날짜 +-7일 최저기온 평균 (기상청 30년 평년값이 아님)
- 대설(참고, 기준 미제공): ASOS 108 일 신적설 >= 5cm(주의보), >= 20cm(경보). 서울 전체 값

출력 (results/)
    extreme_event_episodes.csv            역별 에피소드 목록 (이후 이벤트 목록으로 재사용)
    extreme_event_counts_by_station.csv   역 x 이벤트 단계별 에피소드 수 (split별)
    extreme_event_counts_by_group.csv     역 유형 x 이벤트 단계별 집계
    extreme_event_counts_summary.txt      읽기용 요약과 한계

split: train 2014~2023, validation 2024, test 2025 (model_input_53stations 기준)
실행: 저장소 루트에서 python scripts/count_extreme_events.py
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
PROC = ROOT / "data" / "processed"
RES = ROOT / "results"

RAIN_MERGE_GAP_H = 12  # 호우 에피소드 병합 간격(시간)


def split_of(dates: pd.Series) -> pd.Series:
    y = pd.to_datetime(dates).dt.year
    return np.where(y <= 2023, "train", np.where(y == 2024, "validation", "test"))


# ---------------------------------------------------------------- 입력
def load_station_days() -> pd.DataFrame:
    """역-날짜별 배정 AWS와 역 유형 (모델 입력 파일에서)."""
    src = ROOT / "model_input_53_hourly.csv"
    if not src.exists():
        src = PROC / "model_input_53_hourly.csv.gz"
    sd = pd.read_csv(src, usecols=["station", "date", "aws_id", "group", "type_kr"])
    sd = sd.drop_duplicates(["station", "date"]).reset_index(drop=True)
    sd["date"] = pd.to_datetime(sd["date"])
    return sd


def runs(flag: pd.Series) -> pd.DataFrame:
    """정렬된 일 단위 bool 시리즈(index=날짜)에서 연속 구간(start, end, ndays)."""
    f = flag.astype(bool).values
    d = flag.index
    out = []
    i = 0
    while i < len(f):
        if f[i]:
            j = i
            while j + 1 < len(f) and f[j + 1] and (d[j + 1] - d[j]).days == 1:
                j += 1
            out.append((d[i], d[j], j - i + 1))
            i = j + 1
        else:
            i += 1
    return pd.DataFrame(out, columns=["start", "end", "n_units"])


def hour_episodes(ts: pd.DatetimeIndex, gap_h: int) -> pd.DataFrame:
    """기준을 넘는 시각들을 gap_h 이하 간격이면 하나로 합친 에피소드."""
    if len(ts) == 0:
        return pd.DataFrame(columns=["start", "end", "n_units"])
    ts = ts.sort_values()
    grp = (ts.to_series().diff() > pd.Timedelta(hours=gap_h)).cumsum().values
    df = pd.DataFrame({"t": ts, "g": grp})
    agg = df.groupby("g")["t"].agg(["min", "max", "count"]).reset_index(drop=True)
    agg.columns = ["start", "end", "n_units"]
    return agg


# ---------------------------------------------------------------- 일 단위 (폭염·한파)
def daily_station_weather(sd: pd.DataFrame) -> pd.DataFrame:
    wd = pd.read_csv(PROC / "weather_daily_aws.csv", usecols=["aws_id", "date", "tmax", "tmin"])
    wd["date"] = pd.to_datetime(wd["date"])

    # 평년 최저기온: AWS별 2014~2023, 같은 날짜(1~366) +-7일 평균
    base = wd[wd["date"].dt.year <= 2023].copy()
    base["doy"] = base["date"].dt.dayofyear.clip(upper=365)
    clim = base.groupby(["aws_id", "doy"])["tmin"].mean().unstack()  # aws x 365
    vals = clim.values
    pad = np.concatenate([vals[:, -7:], vals, vals[:, :7]], axis=1)
    smooth = np.stack([pad[:, k:k + 15].mean(axis=1) for k in range(365)], axis=1)
    clim_s = pd.DataFrame(smooth, index=clim.index, columns=clim.columns).stack()
    clim_s = clim_s.rename("tmin_normal").reset_index()
    wd["doy"] = wd["date"].dt.dayofyear.clip(upper=365)
    wd = wd.merge(clim_s, on=["aws_id", "doy"], how="left")

    asos = pd.read_csv(PROC / "weather_daily.csv", usecols=["date", "feels_like_max", "snow_new_cm"])
    asos["date"] = pd.to_datetime(asos["date"])

    d = sd.merge(wd, on=["aws_id", "date"], how="left").merge(asos, on="date", how="left")
    d = d.sort_values(["station", "date"]).reset_index(drop=True)
    # 전날 최저기온은 같은 역의 전날 값(배정 AWS가 바뀌는 날도 역 기준으로 비교)
    d["tmin_prev"] = d.groupby("station")["tmin"].shift(1)
    return d


def daily_events(d: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for st, g in d.groupby("station"):
        g = g.set_index("date")
        defs = {
            ("폭염", "주의보"): (g["tmax"] >= 33, 2, "tmax"),
            ("폭염", "경보"): (g["tmax"] >= 35, 2, "tmax"),
            ("폭염", "중대경보"): ((g["tmax"] >= 39) | (g["feels_like_max"] >= 38), 1, "tmax"),
            ("한파", "주의보(b) -12도 2일"): (g["tmin"] <= -12, 2, "tmin"),
        }
        cold_a = ((g["tmin"] - g["tmin_prev"] <= -10) & (g["tmin"] <= 3)
                  & (g["tmin"] <= g["tmin_normal"] - 3))
        defs[("한파", "주의보(a) 급강하")] = (cold_a, 1, "tmin")
        # 주의보 전체 = (a) 또는 (b): (b)는 2일 연속 구간에 속한 날만 표시
        b_days = pd.Series(False, index=g.index)
        for _, r in runs(g["tmin"] <= -12).iterrows():
            if r.n_units >= 2:
                b_days.loc[r.start:r.end] = True
        defs[("한파", "주의보")] = (cold_a | b_days, 1, "tmin")
        defs[("대설(참고)", "주의보")] = (g["snow_new_cm"] >= 5, 1, "snow_new_cm")
        defs[("대설(참고)", "경보")] = (g["snow_new_cm"] >= 20, 1, "snow_new_cm")

        for (etype, level), (flag, min_len, col) in defs.items():
            r = runs(flag.fillna(False))
            r = r[r.n_units >= min_len]
            for _, e in r.iterrows():
                seg = g.loc[e.start:e.end, col]
                peak = seg.min() if col == "tmin" else seg.max()
                rows.append(dict(station=st, event_type=etype, level=level,
                                 start=e.start, end=e.end, duration=e.n_units, unit="day",
                                 peak=peak, peak_var=col))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 시간 단위 (호우)
END_HOUR = {"before_06": 6, "after_24": 25}
END_HOUR.update({f"h{h:02d}_{h + 1:02d}": h + 1 for h in range(6, 24)})


def aws_hourly_rain() -> pd.DataFrame:
    w = pd.read_csv(PROC / "weather_hourbin_aws.zip", usecols=["aws_id", "date", "time_bin", "rain_mm"])
    w["svc_date"] = pd.to_datetime(w["date"])
    w["t"] = w["svc_date"] + pd.to_timedelta(w["time_bin"].map(END_HOUR), unit="h")  # 구간 끝 시각
    out = []
    for aws, g in w.groupby("aws_id"):
        s = g.groupby("t")["rain_mm"].sum()
        full = pd.date_range(s.index.min(), s.index.max(), freq="h")
        s = s.reindex(full)
        missing = s.isna()
        s = s.fillna(0.0)
        r3 = s.rolling(3, min_periods=1).sum()
        r12 = s.rolling(12, min_periods=1).sum()
        df = pd.DataFrame({"aws_id": aws, "t": full, "r3": r3.values, "r12": r12.values,
                           "missing": missing.values})
        # 운행일: 01시 이전 끝나는 시각(00시, 01시)은 전날 운행일, 02~05시도 전날 밤으로 둔다
        df["svc_date"] = (df["t"] - pd.Timedelta(hours=6)).dt.normalize()
        out.append(df)
    return pd.concat(out, ignore_index=True)


def rain_events(sd: pd.DataFrame, hr: pd.DataFrame) -> pd.DataFrame:
    hr = hr.copy()
    hr["adv"] = (hr["r3"] >= 60) | (hr["r12"] >= 110)
    hr["warn"] = (hr["r3"] >= 90) | (hr["r12"] >= 180)
    hot = hr[hr["adv"]]
    m = sd[["station", "date", "aws_id"]].rename(columns={"date": "svc_date"})
    st_hot = hot.merge(m, on=["aws_id", "svc_date"], how="inner")
    rows = []
    for st, g in st_hot.groupby("station"):
        g = g.set_index("t").sort_index()
        for level, col in [("주의보", "adv"), ("경보", "warn")]:
            ts = g.index[g[col]]
            for _, e in hour_episodes(ts, RAIN_MERGE_GAP_H).iterrows():
                seg = g.loc[e.start:e.end]
                rows.append(dict(station=st, event_type="호우", level=level,
                                 start=e.start, end=e.end,
                                 duration=int((e.end - e.start) / pd.Timedelta(hours=1)) + 1,
                                 unit="hour", peak=seg["r3"].max(), peak_var="rain_3h_mm",
                                 peak_12h=seg["r12"].max()))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- 서울 전체 고유 이벤트 수
def unique_events(ep: pd.DataFrame) -> pd.DataFrame:
    """여러 역에서 겹치는 에피소드를 하나로 합친 '서울 단위' 고유 이벤트 수."""
    rows = []
    for (etype, level), g in ep.groupby(["event_type", "level"]):
        g = g.sort_values("start")
        unit = g["unit"].iloc[0]
        gap = pd.Timedelta(hours=RAIN_MERGE_GAP_H) if unit == "hour" else pd.Timedelta(days=1)
        cur_s, cur_e, k = None, None, 0
        starts = []
        for s, e in zip(g["start"], g["end"]):
            if cur_e is None or s - cur_e > gap:
                if cur_e is not None:
                    starts.append(cur_s)
                cur_s, cur_e = s, e
            else:
                cur_e = max(cur_e, e)
        starts.append(cur_s)
        sp = pd.Series(split_of(pd.Series(starts)))
        rows.append(dict(event_type=etype, level=level, unique_total=len(starts),
                         unique_train=int((sp == "train").sum()),
                         unique_validation=int((sp == "validation").sum()),
                         unique_test=int((sp == "test").sum())))
    return pd.DataFrame(rows)


def official_alert_counts() -> pd.DataFrame:
    """참고: 기존 특보 파일(서울 전체 일 단위)의 연속 특보 구간 수."""
    src = ROOT / "model_input_53_hourly.csv"
    if not src.exists():
        src = PROC / "model_input_53_hourly.csv.gz"
    sd = pd.read_csv(src,
                     usecols=["date", "alert_heat", "alert_cold", "alert_rain", "alert_snow"],
                     nrows=4383 * 20)  # 첫 역만
    sd = sd.drop_duplicates("date")
    sd["date"] = pd.to_datetime(sd["date"])
    sd = sd.set_index("date")
    rows = []
    for c, name in [("alert_heat", "폭염"), ("alert_cold", "한파"), ("alert_rain", "호우"), ("alert_snow", "대설(참고)")]:
        r = runs(sd[c].fillna(0) == 1)
        sp = pd.Series(split_of(r["start"]))
        rows.append(dict(event_type=name, official_total=len(r),
                         official_train=int((sp == "train").sum()),
                         official_validation=int((sp == "validation").sum()),
                         official_test=int((sp == "test").sum()),
                         official_days=int(r["n_units"].sum())))
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- main
def main():
    sd = load_station_days()
    info = sd.drop_duplicates("station")[["station", "group", "type_kr"]]

    d = daily_station_weather(sd)
    ep_daily = daily_events(d)
    hr = aws_hourly_rain()
    ep_rain = rain_events(sd, hr)

    ep = pd.concat([ep_daily, ep_rain], ignore_index=True)
    ep["split"] = split_of(ep["start"])
    ep = ep.merge(info, on="station", how="left")
    ep = ep.sort_values(["event_type", "level", "station", "start"]).reset_index(drop=True)
    ep.insert(0, "event_id", np.arange(1, len(ep) + 1))
    ep.to_csv(RES / "extreme_event_episodes.csv", index=False, encoding="utf-8-sig")

    # 역별 집계 (0건 역 포함)
    levels = ep[["event_type", "level"]].drop_duplicates()
    full = info.merge(levels, how="cross")
    cnt = (ep.groupby(["station", "event_type", "level", "split"]).size()
             .unstack("split", fill_value=0).reset_index())
    for c in ["train", "validation", "test"]:
        if c not in cnt:
            cnt[c] = 0
    bys = full.merge(cnt, on=["station", "event_type", "level"], how="left").fillna(
        {"train": 0, "validation": 0, "test": 0})
    bys[["train", "validation", "test"]] = bys[["train", "validation", "test"]].astype(int)
    bys["total"] = bys[["train", "validation", "test"]].sum(axis=1)
    bys = bys[["station", "group", "type_kr", "event_type", "level", "total", "train", "validation", "test"]]
    bys = bys.sort_values(["event_type", "level", "group", "station"])
    bys.to_csv(RES / "extreme_event_counts_by_station.csv", index=False, encoding="utf-8-sig")

    # 유형별 집계
    rows = []
    for (etype, level, grp), g in bys.groupby(["event_type", "level", "group"]):
        rows.append(dict(event_type=etype, level=level, group=grp, n_stations=len(g),
                         stations_with_event=int((g["total"] > 0).sum()),
                         station_episodes_total=int(g["total"].sum()),
                         station_episodes_train=int(g["train"].sum()),
                         station_episodes_validation=int(g["validation"].sum()),
                         station_episodes_test=int(g["test"].sum()),
                         per_station_median=float(g["total"].median()),
                         per_station_min=int(g["total"].min()),
                         per_station_max=int(g["total"].max())))
    byg = pd.DataFrame(rows)
    uq = unique_events(ep)
    byg = byg.merge(uq, on=["event_type", "level"], how="left")
    byg.to_csv(RES / "extreme_event_counts_by_group.csv", index=False, encoding="utf-8-sig")

    # 강수 결측 시간(02~05시) 영향: 일 24시간 강수 대비 운행시간 강수 비율
    wd = pd.read_csv(PROC / "weather_daily_aws.csv", usecols=["aws_id", "date", "rain_mm"])
    hb = pd.read_csv(PROC / "weather_hourbin_aws.zip", usecols=["aws_id", "date", "rain_mm"])
    hb_d = hb.groupby(["aws_id", "date"])["rain_mm"].sum().rename("rain_bins")
    cmp_ = wd.set_index(["aws_id", "date"]).join(hb_d, how="inner")
    rain_share_missing = 1 - cmp_["rain_bins"].sum() / cmp_["rain_mm"].sum()

    off = official_alert_counts()

    # ---------------- 요약 txt
    L = []
    L.append("극한기후 이벤트 수 (53개 역, 2014-01-01 ~ 2025-12-31)")
    L.append("split: train 2014~2023 / validation 2024 / test 2025")
    L.append("에피소드 = 기준을 만족하는 연속 구간 1개. '역-에피소드'는 역마다 따로 센 수, "
             "'서울 고유'는 여러 역에서 겹치는 것을 하나로 합친 수.")
    L.append("")
    L.append("=" * 100)
    L.append("1. 이벤트 단계별 전체 요약")
    L.append("=" * 100)
    tot = (byg.groupby(["event_type", "level"])
              .agg(stations_with_event=("stations_with_event", "sum"),
                   station_episodes=("station_episodes_total", "sum"),
                   train=("station_episodes_train", "sum"),
                   validation=("station_episodes_validation", "sum"),
                   test=("station_episodes_test", "sum"))
              .reset_index().merge(uq, on=["event_type", "level"]))
    L.append(tot.rename(columns={"stations_with_event": "이벤트있는역(/53)", "station_episodes": "역-에피소드",
                                 "unique_total": "서울고유", "unique_train": "고유_train",
                                 "unique_validation": "고유_val", "unique_test": "고유_test"})
             .to_string(index=False))
    L.append("")
    L.append("=" * 100)
    L.append("2. 역 유형(group) x 이벤트 단계: 역-에피소드 수 (train / validation / test), 역당 중앙값")
    L.append("=" * 100)
    piv = byg.copy()
    piv["cell"] = (piv["station_episodes_train"].astype(str) + "/" + piv["station_episodes_validation"].astype(str)
                   + "/" + piv["station_episodes_test"].astype(str)
                   + "  (역당 " + piv["per_station_median"].map(lambda x: f"{x:g}") + ")")
    piv["key"] = piv["event_type"] + " " + piv["level"]
    nst = info.groupby("group").size()
    p = piv.pivot(index="key", columns="group", values="cell")
    p.columns = [f"{c} ({nst[c]}역)" for c in p.columns]
    L.append(p.to_string())
    L.append("")
    L.append("=" * 100)
    L.append("3. 참고: 기존 특보 파일(서울 전체, 일 단위) 연속 특보 구간 수")
    L.append("=" * 100)
    L.append(off.to_string(index=False))
    L.append("")
    L.append("=" * 100)
    L.append("4. 판단 기준 메모 (이벤트 수 충분성)")
    L.append("=" * 100)
    L.append("- 53개 역은 같은 날씨를 공유하는 경우가 많다(예: 중구 AWS 419에 13개 역). 통계적으로 독립인 표본 수는 "
             "'역-에피소드'가 아니라 '서울 고유' 쪽에 가깝다.")
    L.append("- train 고유 이벤트가 매우 적은 단계(대략 10개 미만)는 단독 분석보다 상위 단계와 합치거나 '참고용'으로 표시하는 것을 권한다.")
    L.append("")
    L.append("=" * 100)
    L.append("5. 정의와 한계")
    L.append("=" * 100)
    L.append("- 특보는 '예상' 기준이지만 여기서는 관측값에 적용했다. 실제 발령 여부와 다를 수 있다(3번 표와 비교).")
    L.append("- 폭염·한파: 역에 배정된 AWS의 24시간 일 최고·최저기온. 폭염 중대경보의 체감온도는 ASOS 108(서울 전체, 5~9월만).")
    L.append("- 한파(a) '아침 최저기온'은 일 최저기온(00~24시)으로 대신했고, 평년은 같은 AWS 2014~2023의 같은 날짜 ±7일 "
             "평균(기상청 30년 평년 아님).")
    L.append(f"- 호우: 시간 자료가 운행 시간대(05~01시)뿐이라 02~05시 강수는 0으로 두었다. 전체 강수 중 이 시간 비율은 "
             f"{rain_share_missing:.1%}이며, 3h·12h 누적은 하한값이다(실제 이벤트가 더 있을 수 있음).")
    L.append(f"- 호우 에피소드: 기준을 넘는 시각끼리 {RAIN_MERGE_GAP_H}시간 이하 간격이면 하나로 합침. "
             "경보 에피소드는 주의보 에피소드의 부분집합(같은 기간을 경보 기준으로 다시 센 것).")
    L.append("- 폭염 경보 에피소드도 주의보 에피소드에 포함된다(단계별로 따로 센 수).")
    L.append("- 대설은 기준이 주어지지 않아 기상청 기준(24시간 신적설 5cm/20cm)을 ASOS 108 일 신적설에 적용한 참고값.")
    L.append("- 2025년은 test이므로 이 표를 근거로 설정을 정할 때는 train(2014~2023) 열만 보아야 한다.")
    (RES / "extreme_event_counts_summary.txt").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
