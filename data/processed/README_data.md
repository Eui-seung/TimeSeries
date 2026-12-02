# 서울 지하철 전처리 결과 (README)

## 저장소에 포함된 파일 / 포함되지 않은 파일
**포함된 파일**
- `data/processed/model_input_9stations.csv` — 모델 입력(단독형 역 9개 × 2014~2025 일별)
- `data/processed/model_input_53stations.csv.gz` — 모델 입력(분류된 53개 역 × 2014~2025 일별, 51열, 압축 csv). 9개 역 파일의 44열 + `type_kr`와 역별 가리기·계단 더미 열(`data_notes.md`의 '53개 분류 역 모델 입력' 절). `notebooks/01b_model_input_53.ipynb`로 만듦
- `data/processed/weather_daily.csv` — 서울 일별 날씨(2014~2025)
- `data/processed/README_data.md`, `data/processed/data_notes.md` — 이 문서와 전처리 기록
- `notebooks/` — 원본에서 위 파일까지 다시 만드는 코드와 분석(`01_preprocessing.ipynb`부터 순서대로). 예전 스크립트는 `legacy/scripts/`
- `notebooks/00_settings.ipynb` — 모델링 설정(역·열 이름·분할·SARIMA 차수). 예전 `config.py`는 `legacy/config.py`

**포함되지 않은 파일** (아래 표·본문에 이름이 나오지만 저장소에는 없음)
- 용량 때문에 제외: `station_daily.csv.gz`, `station_date_hour.csv.gz`, `rawdata/`(지하철 승하차 원본·ASOS 원본), `data/interim/`(`raw_*.pkl`)
- 그 밖에 올리지 않은 것: `group_daily.csv`, `station_map.csv`, `station_type.csv`, `weather_daily_check.csv` 등 `data/processed/`의 나머지 산출물과 `figures/`
- 기준선 모형의 큰 산출물(용량 때문에 제외, 스크립트로 다시 만듦): `model_input_9stations_noalert.csv`(step10), `results/*_daily.csv`(일별 기준선), `results/bayes/`(베이지안 사후분포 표본)
- **원본 데이터 출처**: 서울 지하철 승하차 인원은 서울 열린데이터광장 「서울교통공사_역별 일별 시간대별 승하차인원 정보」(https://data.seoul.go.kr/dataList/OA-12921/F/1/datasetView.do)와 공공데이터포털의 같은 자료(2024년까지, https://www.data.go.kr/data/15048032/fileData.do)이고(사용한 파일 목록은 `data_notes.md`의 '사용 파일'), 날씨는 기상청 기상자료개방포털의 종관기상관측(ASOS) 시간자료 서울(108)이다. 원본은 `rawdata/`와 `rawdata/asos/`에 두면 된다.
- **다시 만드는 방법**: 원본을 `rawdata/`에 두고 `notebooks/01_preprocessing.ipynb`를 위에서 아래로 실행하면(기존 `legacy/scripts/`의 step1~9와 같은 로직) 제외된 파일과 `model_input_9stations.csv`를 다시 만들 수 있다.

서울교통공사 1~8호선 역별·일별·시간대별 승하차 인원(원본: `rawdata/`, 수정하지 않음)을 정리한 결과물입니다.
상세한 결정·근거·이상 기록은 `data_notes.md`에 있습니다. 모든 CSV는 UTF-8(BOM), 열 이름은 영문, 역 이름 값은 한글입니다.

## 범위와 기준
- **기간**: 2014-01-01 ~ 2025-12-31. 2014~2024 = 학습(`split`=train), 2025 = 테스트(`split`=test). 2025년은 전처리를 마쳐 `station_daily`/`group_daily`에 포함됨(아래 '2025년 추가 내용').
- **대상 역**: 서울특별시 소재 역만. 서울 외 소재 24개 노선-역은 `excluded_stations.csv`. 표준역명 기준 224개 역(+값이 전부 0인 6호선 신내는 표에서 제외).
- **사용한 원본**: 2014~2021 연도별 파일, 2022 `…20221231`, 2023 `(23.1~23.12)`, 2024 `(24.1~24.12)`. 겹치는 2023~2024년 다른 파일은 제외(`data_notes.md`).
- **역 이름 통일**: 개명(신천→잠실새내 등)과 환승역(노선 합산)은 `station_map.csv`의 표준역명(`station`) 기준. 환승역은 노선을 합산.
- **역 유형 분류**: 논문(성현곤·김태현 2005) 방식. 2014~2019, 2023~2024년 3월의 평일·토·일(공휴일 제외) 일평균 이용객 수 30개 변수 → 주성분 + oblimin 3요인 → 요인점수 ≥ 1이면 그 기능. 3월에 존재한 연도가 2개 미만이면 분류 제외(Excluded).
- **집계 오류 처리**: 승차 또는 하차 한쪽만 0인 4건은 0인 쪽 값과 합계를 NaN으로 바꾸고 그룹 합계에서 해당 역-일을 뺌(`data_notes.md`).

## 최종 분석용 파일
| 파일 | 행 × 열 | 설명 |
|---|---|---|
| `station_daily.csv.gz` | 975,289 × 19 | **역×날짜 일별 최종 테이블.** `split`(train/test), boarding / alighting / total, 요일(day_of_week, is_weekend), 공휴일(is_public_holiday, holiday_name), 설날·추석 연휴(is_seollal_chuseok), 유형(type_kr, type_en), 분석 그룹(group), 요인점수 3개(score_commercial_leisure / score_residential / score_employment), 사용 연도 수(years_used), `flag_one_side_zero`(집계 오류 NaN 처리 4건=1). 224개 역, 결측 날짜 없음. train 893,529행(2014~2024) + test 81,760행(2025). |
| `group_daily.csv` | 21,915 × 7 | **그룹×날짜 일별 합계.** group(Employment / Residential / Commercial & Leisure / Mixed / Unclassified), date, split, boarding, alighting, total, n_stations(그날 합계에 포함된 역 수). Excluded 역(암사역사공원)과 집계 오류 NaN 역-일은 제외하고 합산. |
| `station_type.csv` | 224 × 8 | **역별 유형 결과.** 요인점수 3개, type_kr(7개 유형 + 미분류 + 분류제외), years_used, status, avg_daily_ridership(3월 선택일 평균 승+하차). |
| `station_date_hour.csv.gz` | 1,787,058 × 25 | 역×날짜×방향(direction: 승차/하차)별 **시간대 20개**(before_06, h06_07 … h23_24, after_24). 환승역은 노선 합산. 2021년은 h23_24에 '23시 이후' 합산 값이 들어 있고 after_24는 비어 있음(`flag_23plus_merged`=1). 집계 오류 4건은 해당 방향 행이 NaN(`flag_one_side_zero_set_nan`=1). |
| `weather_daily.csv` | 4,383 × 11 | **서울(ASOS 108) 일별 날씨, 2014-01-01~2025-12-31 (feels_like_max 외 결측 없음).** date, temp_mean / tmax / tmin(℃), rain_mm(일 합계), snow_depth_max(cm, 일 최대), snow_new_cm(3시간신적설 일 합계), wind_mean(m/s), rh_mean(%), feels_like_max(℃, 기상청 여름철 식으로 시간별 계산 후 일 최대, 5~9월만 값이 있고 10~4월은 NaN), precip_flag9_hours. 강수·적설·신적설 빈칸은 0 처리(`data_notes.md` 마지막 절). 날짜(date)로 `station_daily`/`group_daily`에 붙임. |
| `weather_daily_check.csv` | 12 × 10 | 연도별 시간 빈틈 점검표(기대·실제 시간 수, 12월 31일 시간 수, 1월 1일 0시 유무, 기온·습도 빈 시간 수, NaN 일수). |
| `model_input_9stations.csv` | 39,447 × 44 | **모델 입력: 단독형 역 9개 × 2014-01-01~2025-12-31 일별** (날짜 빈틈·`total` 결측 없음). 열 설명은 아래 '모델 입력 열 설명'. |

## 역 이름 통일·범위 (2~3단계)
| 파일 | 행 | 설명 |
|---|---|---|
| `station_map.csv` | 482 | 원본 이름(raw_name) × 노선 → 표준역명(station) 대응. 시작·종료일, 유효일수, 환승 그룹의 노선 수, 서울 소재 여부(in_seoul), 제외 사유. |
| `rename_candidates.csv` | 3 | 이름 변경 후보(신천→잠실새내, 동대문역사문화공원5→동대문역사문화공원, 뚝섬유원지→자양). 변경 전후 28일 일평균 승차 포함. |
| `new_closed_stations.csv` | 16 | 개명이 아닌 신설 역(5호선 하남 구간·8호선 남위례·암사역사공원 등)과 자료상 소멸 역(7호선 부천 구간 9개). |
| `excluded_stations.csv` | 24 | 서울 외 소재라 제외한 노선-역, 소재지와 확인 방식. |
| `always_present_stations.csv` | 222 | 2014~2024년 매년 연 300일 이상 값이 있는 역. |
| `station_presence_by_year.csv` | 224 | 역별 연도별 존재 일수. |
| `file_structure.csv` | 14 | 1단계 원본 파일 구조 요약(형식, 기간, 누락일, 시간대 수 등). xlsx 3개의 형식 표기 오류를 스크립트 정리 때 바로잡음. 2025 파일은 포함하지 않음. |

## 역 유형 분류 (4단계)
| 파일 | 행 | 설명 |
|---|---|---|
| `station_type_lists.csv` | 8 | 유형별 역 수와 역 목록(미분류 포함). |
| `step4_variable_definition_test.csv` | 5 | 변수 정의(비율 vs 이용객 수)별 고유값·누적분산 비교. 이용객 수 정의에서 논문과 같은 3요인 구조가 나와 채택. |
| `step4_table2_comparison.csv` | 10 | 고유값·%분산·%누적, 논문 표 2와 나란히. |
| `step4_table3_comparison.csv` | 30 | 변수 30개의 oblimin 패턴 행렬 적재량과 논문 표 3 일치 여부(23/30 일치). |
| `step4_table4_comparison.csv` | 54 | 논문 표 4의 역별 유형 비교(일치 41 / 부분 일치 5 / 불일치 8). |
| `yearly_station_types.csv` | 223 | 연도별(각 3월) 분류 결과와 역별 안정도. |
| `yearly_agreement_summary.csv` | 8 | 연도별 고유값, 분류 역 수, 통합 분류와의 일치율. |
| `yearly_agreement_pairwise.csv` | 8 | 연도쌍 유형 일치율(%) 행렬. |
| `station_type_change_vs_2005.csv` | 21 | 논문 그림 4 대비 영역이 바뀐 역(신규·이탈·이동). |

## 데이터 품질 점검 (5단계)
| 파일 | 행 | 설명 |
|---|---|---|
| `data_quality_summary.csv` | 18 | 결측일·0인 날·집계 오류·급감일 요약표. |
| `data_quality_missing_zero.csv` | 4 | 역별 결측·0인 날 상세(강일, 신내, 암사역사공원). |
| `anomaly_drop_days_station.csv` | 17,870 | 역 단위 급감(전주 같은 요일 대비 −50% 이하) 목록과 공휴일 여부. |
| `anomaly_drop_days_group.csv` | 358 | 그룹 단위 급감 목록. |
| `anomaly_drop_by_year.csv` | 11 | 연도별 급감 역-일 수. |
| `new_year_check_2025.csv` | 3 | 2025 파일 점검에서 나온 이름 변경 목록(확인 대기). |

## 그림 (`../../figures/`, PNG 300dpi, 텍스트는 영어·역 이름은 한글)
| 파일 | 설명 |
|---|---|
| `fig_hourly_profile_4stations.png` | 논문 그림 2 재현. 강남·강변·명동·아현의 평일/주말 승차·하차 시간대 분포(자기 방향 하루 합 대비 %). |
| `fig_station_type_venn.png` | 논문 그림 4 재현. 3기능 벤 다이어그램과 미분류 개수. |
| `fig_group_daily_trend.png` | 그룹별 일별 이용객 추이(7일 이동평균, 절대값과 2019년=100 지수). |
| `fig_eda_weekly_pattern_2024.png` | EDA: 2024년 한 해 전체 이용량 변화와 주별 반복성(일별 추이, 요일별 분포, 자기상관). 요일별 수치는 `eda_weekly_pattern_2024.csv`. |

## 사용 시 주의
- 분류된 역은 53개, 미분류는 170개(76%). 점수가 이용객 수 기반이라 규모가 큰 역이 분류되기 쉬움(분류된 역 일평균 이용객 중앙값은 미분류의 약 3.5배).
- 연도별(각 3월)로 돌렸을 때 28개 역은 연도에 따라 유형이 바뀜(`yearly_station_types.csv`).
- 급감일은 대부분 공휴일·명절이므로 이상값 처리 시 `is_public_holiday`, `is_seollal_chuseok`를 함께 볼 것.
- 이전 한글 열 이름과의 대응은 `data_notes.md` 맨 아래 대응표.
- 전처리 코드는 `notebooks/01_preprocessing.ipynb`에 있음(예전 스크립트는 `legacy/scripts/`).

## 코드 (`../../notebooks/`, 예전 방식은 `../../legacy/scripts/`)
전처리는 `notebooks/01_preprocessing.ipynb`에 단계별 셀로 들어 있습니다. 같은 로직의 예전 파이썬 파일(`step1_load_raw.py` … `step9_model_input.py`, `common.py`)과 실행 방법은 `legacy/scripts/README.md`에 있습니다.
1~6단계를 별도 폴더에서 처음부터 실행해 이 폴더의 파일과 비교했고, 17개 파일이 값까지 동일했습니다.

## 2025년 추가 내용 (테스트 기간, 완료)
- 원본: `rawdata/서울교통공사_역별 일별 시간대별 승하차인원_20251231.csv`. 형식은 2023년 파일과 같고, 파일 끝의 빈 행 134개를 제외하면 365일 완전(누락·중복·음수·NaN 없음).
- 같은 스크립트(`scripts/step7_add_test_year.py`)로 역명 통일 → 서울 외 역 제외 → 일별·그룹별 합계를 만들어 `station_daily`/`group_daily`에 `split=test`로 추가. 224개 역, 새로 생긴 역·사라진 역 없음. 유형은 다시 분류하지 않고 기존 `station_type.csv`를 그대로 붙임.
- **이름이 바뀐 역 3건**(2025-04-01부터, 목록은 `new_year_check_2025.csv`)
  - 4·6호선 삼각지 → 삼각지(전쟁기념관): 부기명을 지우면 같은 이름이라 표준역명 `삼각지` 그대로.
  - 4호선 당고개(409) → 불암산: 같은 역으로 보고 표준역명은 기존 `당고개`로 유지(학습 파일 변화 없음). 2025-04-01 이후 행도 `station`은 `당고개`이고 실제 이름은 `station_map.csv`의 raw_name `불암산`으로 확인 가능.

## 모델 입력 열 설명 (`model_input_9stations.csv`)
대상 역: Employment(시청·역삼·선릉), Commercial & Leisure(신촌·혜화·신사), Residential(서울대입구·수유·연신내). 근거와 날짜 확인 출처는 `data_notes.md` 마지막 절.

| 열 | 설명 |
|---|---|
| `station`, `district`, `date` | 역, 자치구(특보 권역 연결용), 날짜 |
| `split` | 2014~2023 train, 2024 validation, 2025 test |
| `boarding`, `alighting`, `total`, `flag_one_side_zero` | `station_daily`와 같음 (이 9개 역은 `total` 결측 0) |
| `day_of_week`, `is_weekend`, `group` | 요일, 주말(토·일) 여부, 역 유형 |
| `score_commercial_leisure`, `score_residential`, `score_employment` | 역별 요인점수(역마다 한 값) |
| `holiday` | 공휴일·대체·임시공휴일·선거일 = 1 (`station_daily.is_public_holiday`) |
| `labor_day` | 매년 5월 1일(근로자의 날) = 1 (전 역; 법정 공휴일이 아니라 `holiday`에는 없음) |
| `myeongjeol_pm2` | 설날·추석 당일 ±2일 = 1 (처음에는 ±1일인 `myeongjeol_pm1`이었으나 2026-11-10 ±2일로 넓히고 이름을 바꿈) |
| `covid` / `mers` / `strike` | 2020-02-01~2022-04-30 / 2015-05-20~2015-07-28 / 2016-09-27~29, 2022-11-30, 2023-11-09~10 = 1 (전 역) |
| `rally_cityhall` | 시청역만: 2016-10-29~2017-04-29, 2024-12-07~2025-04-05 사이의 토요일 = 1 (그 외 역은 0) |
| `fare_2015`, `fare_2023`, `fare_2025`, `climate_card` | 요금 인상 2015-06-27 / 2023-10-07 / 2025-06-28, 기후동행카드 2024-01-27부터 1 (전 역) |
| `summer_vacation` | 매년 7월 마지막 월요일 ~ 8월 둘째 일요일 = 1 (전 역; 연 14일, 7월 마지막 월요일이 25일인 2016·2022년은 21일, 12년 합계 182일) |
| `sillim_line`, `sinbundang_ext` | 2022-05-28부터 1: 서울대입구만 / 신사만 (그 외 역은 0) |
| `temp_mean` … `precip_flag9_hours` (10열) | `weather_daily.csv`를 `date`로 붙임. `feels_like_max`는 5~9월만 값 있음 |
| `alert_heat`, `alert_cold`, `alert_rain`, `alert_snow` | 기상특보(폭염·한파·호우·대설) 활성 = 1. 팀 저장소 `서울_날씨특보_활성상태_일별_onehot.csv`를 `date`로 붙임. **서울 전체 기준이라 9개 역 모두 같은 값**(권역 미구분. 선행연구는 통보문에서 4개 권역을 구분함), **주의보·경보 단계 구분 없음**. 2014-01-01~07은 비어 있음(NaN) |
| `any_alert` | 위 4개 중 하나라도 1이면 1 (2014-01-01~07은 NaN) |
| `alert_unknown` | 2014-01-01~07(특보 파일이 2014-01-08부터 시작해 특보 여부를 알 수 없는 7일) = 1. 가리기용이라 `config.MASK_COLS`에 들어 있음 |

역별 가리기 열이 1인 날 수 (전체 4,383일씩):

| 역 | holiday | labor_day | myeongjeol_pm2 | covid | mers | strike | rally_cityhall | alert_unknown | total 결측 |
|---|---|---|---|---|---|---|---|
| 시청 | 215 | 12 | 120 | 820 | 70 | 6 | 45 | 7 | 0 |
| 역삼 | 215 | 12 | 120 | 820 | 70 | 6 | 0 | 7 | 0 |
| 선릉 | 215 | 12 | 120 | 820 | 70 | 6 | 0 | 7 | 0 |
| 신촌 | 215 | 12 | 120 | 820 | 70 | 6 | 0 | 7 | 0 |
| 혜화 | 215 | 12 | 120 | 820 | 70 | 6 | 0 | 7 | 0 |
| 신사 | 215 | 12 | 120 | 820 | 70 | 6 | 0 | 7 | 0 |
| 서울대입구 | 215 | 12 | 120 | 820 | 70 | 6 | 0 | 7 | 0 |
| 수유 | 215 | 12 | 120 | 820 | 70 | 6 | 0 | 7 | 0 |
| 연신내 | 215 | 12 | 120 | 820 | 70 | 6 | 0 | 7 | 0 |


### 2026/11/11 baseline model data
model_input_9stations.csv에서 weather_daily.csv기준으로 특보 발효 2주 데이터를 nan으로 masking

- 파일: `model_input_9stations_noalert.csv` (코드 `scripts/step10_mask_alert.py`, step9 다음에 실행). 특보가 없을 때의 기준선 모형용.
- 특보 날짜는 `weather_daily.csv`가 아니라 `model_input_9stations.csv`의 `any_alert`(팀 특보 파일 기준)를 씀.
- `alert_window` 열 추가: 특보일(`any_alert`=1)부터 특보가 끝난 뒤 14일까지 = 1. 이 날은 `boarding`, `alighting`, `total`을 NaN으로 가림(날짜·나머지 열은 그대로).
- `any_alert`가 빈 2014-01-01~07은 창을 만들지 않음(이 7일은 `alert_unknown`으로 이미 가려짐).
- 가린 날: 역당 2,168 / 4,383일(49.5%), 9개 역 모두 같음. split별 train 1,739/3,652(47.6%), validation 192/366(52.5%), test 237/365(64.9%).

주의할 점
여름 폭염특보가 자주 반복돼서 7~9월은 대부분 가려짐. 여름 패턴이 거의 반영되지 않음.
test가 65% 가려져서 평가에 쓸 수 있는 날이 약 128일뿐.

### 2026/11/11 기준선 모형 (BSTS, 비교용 SARIMAX)
특보가 없을 때의 기준선을 만들고, 특보 구간의 실제값과 비교해 특보 효과를 봄 (CausalImpact 방식).

코드 (`scripts/`, 저장소 루트 `TimeSeries/`에서 실행)
- `scripts/bsts_model.py`: 9개 역 × 특보 가리기 기간(7일, 14일) 적합. `--model sarimax`로 같은 설정의 SARIMAX
- `scripts/bsts_report.py`: 두 모형의 train vs validation 비교표와 그림
- `scripts/bsts_impact.py`: 특보 구간 전후 비교 그림 (실제 vs 기준선, 날마다의 효과, 누적 효과). `--station 신촌 --after 7 --date 2018-01-25`처럼 다른 구간도 그릴 수 있음
- 실행 순서: `python scripts/bsts_model.py` → `python scripts/bsts_model.py --model sarimax` → `python scripts/bsts_report.py` → `python scripts/bsts_impact.py`

설정
- 데이터: `model_input_9stations.csv`. 특보 창은 스크립트 안에서 바로 계산함(14일 창은 위 `model_input_9stations_noalert.csv`와 같은 정의)
- y = log(total). `config.MASK_COLS`가 1인 날과 특보 창(특보일 ~ 해제 후 7일 또는 14일)은 y=NaN(날짜 유지)
- 기간: train 2014~2023 적합, validation 2024는 계수를 고정하고 하루 앞 예측, test 2025는 쓰지 않음
- 통제 변수(두 모형 같음): 연간 계절성(푸리에 sin/cos 4쌍), `STEP_COLS`, `summer_vacation`, 역별 `STATION_STEP`, 비(`log(1+rain_mm)`, 당일 + 1~3일 전)
- BSTS: statsmodels `UnobservedComponents`, local level + AR(1) + 주간 계절성(주기 7, 확률적). 최대우도 추정
- SARIMAX: (1,0,1)(1,1,1,7) (`config.ORDER`, `SEASONAL_ORDER`)
- 특보 구간의 기준선은 구간 시작 직전까지의 정보만으로 이어서 예측한 값. 누적 효과의 95% 구간은 기준선 경로 2,000번 시뮬레이션으로 구함

모형을 만들며 바꾼 점
- AR(1) 추가: 수준 성분만 있으면 하루짜리 충격(예: 역삼 2018-12-24)이 수준에 영구 반영돼 긴 가림 구간의 기준선이 15~45% 틀어짐
- 연간 계절성을 상태가 아닌 회귀로 둠: 상태로 두면 첫해(2014)에 아직 추정이 안 돼 기준선이 크게 틀어짐
- 날씨 변수는 학습 관측일 중 0이 아닌 날이 30일 미만이면 뺌. 극한 날씨인 날은 거의 다 특보 구간이라 가려져서 `heat_excess` 0일, `cold_excess` 1일(0.9℃), `snow` 약 20일(최대 4.3cm)만 남음. 이 계수를 −17.8℃(2018-01), 신적설 20cm(2024-11)에 곱하면 기준선이 실제의 2~3배로 튐. 결과적으로 남는 날씨 변수는 비뿐
- 위 문제를 고치기 전에 보고했던 "상업 역에서 한파·대설에 5~15% 감소"는 이 계수 때문에 생긴 값이라 쓰지 않음

결과 (`results/baseline_train_vs_valid.csv`, 평소 날 = 마지막 특보일로부터 15일 이상 지난 날)
- 평소 날 validation MAPE: 1.5~5.6%. 시청이 가장 큼(BSTS 5.3~5.6%, SARIMAX 4.9%), 나머지는 1.5~3.9%
- validation 오차가 train과 비슷하거나 더 작아 과적합 징후 없음
- BSTS와 SARIMAX의 차이는 대부분 0.1%p 안쪽. 시청만 SARIMAX가 0.4~0.65%p 나음
- 7일과 14일 가리기의 평소 날 정확도는 거의 같음. 14일 창에서 해제 후 8~14일의 차이는 train −0.1~+1.5%로 작아 7일이면 충분해 보임(7일이면 학습 관측일이 약 300일 더 많음)
- 특보일 효과는 대부분 ±5% 안. 예시 구간(`results/figures/impact_*.png`, 7일 가리기) 5개 모두 95% 구간에 0이 들어감. 두 모형의 추정치가 거의 같음
  - 신촌 2018-01 한파 −2.5%, 역삼 2018-01 한파 +2.7%, 신촌 2024-01 한파 −5.1~−5.8%, 신촌 2024-07~09 폭염·호우 −2.8~−3.6%, 신촌 2024-11 폭설 −1.3~−1.8%
- 수렴: BSTS 수유 14일 하나만 미수렴(재시도 후에도), SARIMAX는 18개 모두 수렴

결과 파일 (`results/`)
- `bsts_*.csv`, `sarimaxbl_*.csv`: fitinfo(수렴·AIC·뺀 열), coef, accuracy, alert_effect, daily(일별 기준선·95% 구간·효과). 기존 `sarimax_*.csv`(sarimax_asos.py 결과)와는 별개
- `baseline_train_vs_valid.csv`(두 모형), `bsts_train_vs_valid.csv`(BSTS만)
- `figures/baseline_train_vs_valid_mape.png`, `figures/baseline_valid2024_series_7d.png`, `_14d.png`, `figures/impact_*.png`

#### 베이지안 BSTS 추가 (2026-11-11)
- 코드: `scripts/bsts_bayes.py`(실행) + `scripts/bsts_bayes.R`(MCMC). `python scripts/bsts_bayes.py` 후 `bsts_report.py`, `bsts_impact.py`를 다시 실행하면 세 모형(BSTS 최대우도, BSTS 베이지안, SARIMAX)이 같이 비교됨
- 필요: R(CRAN 배포판, `C:\Program Files\R\R-4.6.2`) + `install.packages(c('bsts', 'CausalImpact'))`. 다른 경로면 환경변수 `RSCRIPT`로 지정. conda-forge의 Windows용 `r-bsts`는 반복 2번도 끝나지 않고 멈춰서 쓰지 않음
- GPU는 쓰지 않음: R bsts는 CPU 전용이고, 날짜 순서대로 계산하는 구조라 GPU 이득이 작음. 모형 하나에 MCMC 약 2.5분, 18개를 6개씩 병렬로 약 10분
- 모형: 최대우도 BSTS와 같은 구조(local level + AR(1) + 주간 계절성 + 같은 회귀 X). MCMC 5,000번, 앞 1,000번 버림, 10번마다 하나 → 사후분포 표본 400개
- spike-and-slab: 통제 변수(푸리에·계단 더미·여름휴가)는 포함 확률 1로 고정, 날씨 변수(비 당일·1~3일 전)는 0.5에서 시작
- 예측: 표본마다 그 모수로 칼만 필터를 돌려 하루 앞 예측분포를 구하고 섞음 → 모수 불확실성이 구간에 들어감. bsts는 시계열이 NA로 시작하면 오류가 나서 첫 관측일(2014-01-18)부터 넣음
- 결과 파일: `results/bstsbayes_*.csv`(coef에 변수별 사후 포함 확률 `incl_prob`), 사후분포 표본은 `results/bayes/`

결과
- 날씨 변수 사후 포함 확률: 당일 비는 역삼을 뺀 8개 역에서 0.8~1.0, 비 1~3일 전은 모든 역에서 0~0.02 → 비 효과는 당일에만 있음. 역삼은 당일 비도 0
- 평소 날 validation MAPE: 베이지안 2.8% vs 최대우도 BSTS 2.6%, SARIMAX 2.6% (역 평균). 점예측은 조금 나쁨
- 95% 구간: 베이지안이 더 넓음(폭 중앙값 22% vs 17%). 구간 밖 날 비율이 train 3.0~3.3%, validation 2.1~2.4%로 목표 5%보다 적어 조금 보수적임. 최대우도 모형은 train 약 5%, validation 3.4~3.8%
- 특보 구간 효과는 세 모형이 거의 같음 (예: 신촌 2024-01 한파 BSTS −5.1%, 베이지안 −4.8%, SARIMAX −5.8%). 예시 5개 모두 95% 구간에 0이 들어감
