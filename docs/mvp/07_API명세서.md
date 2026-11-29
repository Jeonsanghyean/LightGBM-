# 07. API 명세서 — 모듈 인터페이스 명세

선행 문서: [03_기능명세서](03_기능명세서.md), [05_권한정책](05_권한정책.md), [06_ERD](06_ERD.md) · 표기는 [README](README.md) 참고

## 0. 이 앱에 HTTP API가 없는 이유와 대체 범위
**[보완]**
- 이 앱은 Streamlit 단일 프로세스다. 화면 코드(`views/*.py`)가 처리 코드(`src/*.py`)의 **파이썬 함수를 직접 호출**하며, 외부에 공개한 HTTP 경로(예: `POST /api/...`)가 **없다**
- Streamlit 서버가 쓰는 내부 웹소켓은 화면 갱신용이고 이 프로젝트가 정의한 API가 아니다. `localhost`에서만 열린다 (05 권한 정책)
- 그래서 규칙의 작성 항목을 다음처럼 바꿔 적용한다

| 규칙 항목 | 이 문서에서 |
|---|---|
| 경로 | 모듈.함수 (또는 명령행 명령) |
| HTTP 메서드 | 동작 종류: 조회 / 생성 / 수정 / 삭제 / 계산 |
| 요청 파라미터 | 함수 인자 |
| 응답 형식 | 반환값 |
| 인증·인가 조건 | 호출할 수 있는 역할 (05의 R-*) |
| 오류 코드 | 예외 종류와 조건, 또는 오류 목록 반환 |

서비스로 바꿔 HTTP API를 만들게 되면 아래 함수가 그대로 엔드포인트 후보가 된다 (예: `PersonalStore.set_feedback` → `PUT /transactions/{id}/feedback`). 지금은 범위 밖이다.

## 1. 개인 저장소 — `src/store.py` `PersonalStore(folder=None)`
생성 시 폴더가 없으면 만들고 권한을 사용자 전용으로 설정, 표 3개(`transactions`, `import_log`, `feedback`)가 없으면 만든다. `folder`를 비우면 `FDS_PERSONAL_DIR` 또는 `%LOCALAPPDATA%\CardFDS`.
호출 역할: R-USER(화면 S1·S2·S3·S4·S6을 통해), R-SCORE(`query` 결과를 받아 계산). **R-TRAIN 호출 금지** (TC-SEC-05)

| 함수 | 동작 | 인자 | 반환 | 오류 | 기능 |
|---|---|---|---|---|---|
| `insert(df)` | 생성 | 공통 스키마 표 | 저장 건수 `int` | `ValueError("저장 전 검증 실패: …")` — `schema.validate` 위반 시 아무것도 저장 안 함. 같은 ID가 이미 있으면 `sqlite3.IntegrityError` | F5, F6 |
| `replace(df)` | 수정 | 같은 `transaction_id`의 고친 행 | 저장 건수 | `insert`와 같음 | F7, F8 결과 저장 |
| `delete(ids, keep_feedback=False)` | 삭제 | 거래 ID 목록 | 삭제 건수 | — | F7 |
| `wipe()` | 삭제 | — | 없음 | — | F7 (거래·업로드 기록·확인 결과 전부 + VACUUM) |
| `query(start=None, end=None, card=None)` | 조회 | 기간(YYYY-MM-DD), 카드 별칭 | 공통 스키마 표 (날짜·시각 순) | — | F3, F4, F7, F8, F10 |
| `cards()` / `count()` | 조회 | — | 카드 별칭 목록 / 건수 | — | S1, S6 |
| `log_import(file_bytes, saved, errors, dups)` | 생성 | 파일 내용, 건수 3개 | 없음 | — | F6 (파일 해시만 저장) |
| `set_feedback(items)` | 생성·수정·삭제 | `{거래 ID: "확인함" \| "사기였음" \| None}` (None·빈 값 = 기록 삭제) | 처리 건수 | `ValueError("허용되지 않는 확인 결과")`, `ValueError("저장되지 않은 거래 ID n건")` — 아무것도 저장 안 함 | F13 |
| `feedback()` | 조회 | — | `transaction_id, status, noted_at` 문자열 표 (비어 있어도 문자열 열) | — | F13 |

## 2. 개인 거래 입력 — `src/sources/personal.py`
호출 역할: R-USER (S6)

| 함수 | 동작 | 인자 | 반환 | 오류 | 기능 |
|---|---|---|---|---|---|
| `manual_entry(date, time_str, amount, currency, merchant=None, address=None, ttype=None, card_alias=None)` | 계산 | 폼 입력값 | `(정상 행 표, 오류 행 표)` | 형식 오류는 예외 대신 오류 행 표(`row`, `reason`)로 반환 | F5 |
| `read_any(data, filename)` | 계산 | 파일 바이트, 파일명 | 문자열 표 | 읽기 실패 시 예외 → 화면이 "파일을 읽을 수 없습니다"로 바꿔 표시 | F6 |
| `guess_mapping(columns)` | 계산 | 원본 열 이름들 | `{대상 필드: 원본 열 또는 None}` (대상 10개: datetime, date, time, amount, currency, merchant_name, merchant_address, transaction_type, transaction_status, card_alias) | — | F6 |
| `normalize(raw, mapping, default_currency="KRW", default_card="내 카드")` | 계산 | 원본 표, 매핑 | `(공통 스키마 거래, 오류 행[원본 행번호·사유·원본 값])` | 오류 행은 저장 대상에서 빠짐 | F6 |
| `find_duplicates(new, existing=None)` | 계산 | 새 행, 저장된 행 | 불리언 Series (True = 중복 의심) | — | F5, F6, F7 |
| `refresh_derived(df)` | 계산 | 편집한 행 | `(행, 오류 문장 목록)` | 오류 문장이 있으면 화면이 저장하지 않음 | F7 |

## 3. 민감정보 검사 — `src/privacy.py`
호출 역할: R-USER (S6 저장 전)

| 함수 | 인자 | 반환 | 기능 |
|---|---|---|---|
| `scan(df, max_rows=5000)` | 검사할 표 (앞 5,000행 표본) | `ScanResult(drop_columns, findings, masked_card_columns)`, `.clean` = 제거할 열 없음. **값은 담지 않고 열 이름·건수만** | F5, F6, F9 |
| `drop_sensitive(df, res)` | 표, 검사 결과 | 민감 열을 뺀 표 | F6 |
| `luhn_ok(number)` | 숫자 문자열 | Luhn 통과 여부 (13~19자리) | F9 |

## 4. 위험도 — `src/risk.py`
호출 역할: R-SCORE (S6·S4에서 R-USER가 실행). **`feedback` 읽지 않음**

| 함수 | 인자 | 반환 | 비고 | 기능 |
|---|---|---|---|---|
| `score(df)` | 개인 거래(공통 스키마) | `(결과 표, 점검 dict)`. 결과 열: `raw_score`, `fraud_probability`, `risk_level`, `top_factors`(상위 3개: feature·contribution·reason), `rules`, `note`, `model_version`, `prev_gap_min`, `prev_amount_ratio` 등 | 보류 거래는 점수 NaN + "판단 보류" + 사유 | F8, F10 |
| `distribution_check(scored)` | 점수 낸 행 | `{checked, out_of_range{특징: 비율}, warn, warn_features}` | 30% 초과 시 `warn=True` | F8 |
| `card_profile(df)` | 개인 거래 | (카드, 통화)별 금액 중앙값·사분위·자주 쓰는 시간대 3개·일평균 건수 | | F8 |
| `to_store_rows(df, res)` | 원래 거래, 결과 | 결과 4개 열을 붙인 저장용 행 | `PersonalStore.replace`에 넘김 | F8 |
| `risk_level(score, t_high, t_watch)` | 점수, 임계값 2개 | 높음 / 주의 / 낮음 / 판단 보류(NaN) | | F3, F8 |
| `thresholds()` / `personal_thresholds()` | — | 미국 v1 (0.692, 0.070) / 개인 모델 (0.712, 0.112) | `models/thresholds.json`, `models/v2/personal_model.json` | F3, F8, F10 |

## 5. 스키마·변환·특징
호출 역할: R-TRAIN, 변환 명령, (검증은 R-USER 저장 경로에서도)

| 함수 | 인자 | 반환 | 오류 | 기능 |
|---|---|---|---|---|
| `schema.conform(df)` | 표 | 27개 열·타입을 맞춘 표 (없는 열은 NULL) | — | F1 |
| `schema.validate(df)` | 표 | 위반 문장 목록 (빈 목록 = 통과) | — | F1, F5~F7 |
| `schema.pseudonymize(values, prefix)` | 키 Series | SHA-256 앞 16자리 | — | F1 |
| `sources.sparkov.to_common(raw)` | Sparkov 원본 표 | 공통 스키마 표 | — | F1 |
| `sources.aihub_card.to_common(raw, codebook=None)` | AI-Hub 원본 표 | `(공통 스키마, extra)` | `ValueError("필수 열 없음")` | F2 |
| `sources.aihub_card.assign_segments(common)` | 공통 스키마 | 구간 Series (train/valid/test) | — | F2 |
| `features_ext.add_extended(df, extra=None)` | 공통 스키마 (+한국 extra) | `transaction_id` + 신규 특징 10개 | — | F3, F4, F12 |

## 6. 실험 — `src/experiments_country.py`
호출 역할: R-TRAIN

| 함수 | 인자 | 반환 | 기능 |
|---|---|---|---|
| `run_us()` | — (미국 특징 파일) | E1·E4·E5 결과 표 dict (`perf`, `thr`, `calib`, `loc`, `abl`) | F12 |
| `load_kr(path)` | 한국 특징 파일 | `{train, valid, test}` 시간순 표. 라벨 해석 불가 행 제외 | F12 |
| `run_kr(seg)` | 한국 구간 | E2·한국 E4·E5·E6 결과 dict (+`types`) | F12 |
| `run_cross(us, kr)` | 두 나라 구간 | E3 표 (학습 국가·평가 국가·AP·기준선·임계값 정책별 비용) | F12 |
| `status_table(kr_available, kr_types=False)` | 한국 데이터·유형 유무 | 실험 상태 표 (측정 / 미측정) | F11, F12 |

## 7. 명령행 인터페이스
호출 역할: R-USER가 터미널에서 실행 (R-TRAIN 코드를 구동)

| 명령 | 입력 | 출력 | 실패 시 |
|---|---|---|---|
| `python -m src.build_data` | `data/raw/*.csv` | `data/features.parquet`, `outputs/*.csv` 일부 | 필수 열 누락 시 중단 |
| `python -m src.experiments` | `data/features.parquet` | v1 실험 결과, `models/*.joblib`, `outputs/test_scores.parquet` | — |
| `python -m src.sources.sparkov` | 원본 + v1 분할 | `data/research/us/transactions.parquet` | 스키마 검증 실패 시 사유 출력 후 종료 |
| `python -m src.sources.aihub_card` | `data/research/kr/raw/*.csv` | 한국 변환본, `kr_quality.csv`, `kr_label_types.csv` | 원본 없으면 안내만 출력 (B안) |
| `python -m src.build_features_v2` | 변환본 | `features_v2.parquet`, `feature_checks_v2.csv` | 한국 변환본 없으면 한국 건너뜀 |
| `python -m src.experiments_country` | 특징 파일 | `outputs/v2/*.csv` (+한국 결과) | 한국 없으면 한국은 미측정 |
| `python -m src.experiments_country --e4b` / `--personal` | 미국 특징 | E4b 분해 / 개인 점수용 모델 | — |
| `streamlit run app_v2.py` | — | `localhost` 대시보드 | — |

## 8. 기능 명세서·권한·ERD와의 일치 점검

| 점검 | 결과 |
|---|---|
| 03의 처리 규칙과 함수 동작 | 일치. 예: F13 "저장된 거래 ID만" = `set_feedback`의 `ValueError` 조건 |
| 05의 권한과 호출 역할 | 일치. `PersonalStore`·`feedback`은 R-TRAIN·R-SCORE가 부르지 않음 (TC-SEC-05, TC-FB-05) |
| 06의 표·관계와 함수 | 일치. 논리적 FK는 `set_feedback`·`delete`·`wipe`가 보장 |
