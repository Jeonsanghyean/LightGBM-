# 06. ERD — 데이터베이스 관계도

선행 문서: [03_기능명세서](03_기능명세서.md), [05_권한정책](05_권한정책.md) · 표기는 [README](README.md) 참고

**[기존: 확장설계서 3장 표 4]** 공통 거래 스키마(27개 필드)를 옮기고, **[보완]** 표 4에 없던 `import_log`·`feedback` 표, PK·FK·제약 조건, 연구용 파일 사이의 관계를 정리했다.
근거 코드: `src/schema.py`(열·제약), `src/store.py`(SQLite), `src/sources/*.py`·`src/build_features_v2.py`(파일)

저장소는 두 개로 **물리적으로 분리**되어 있고, 둘 사이에는 관계(키 연결)가 없다.

| 저장소 | 형식 | 위치 | 쓰는 기능 |
|---|---|---|---|
| A. 개인 저장소 | SQLite | `%LOCALAPPDATA%\CardFDS\personal.db` | F5~F8, F13 |
| B. 연구 데이터 | Parquet 파일 | `data/research/{us,kr}/`, `data/features.parquet`, `outputs/` | F1·F2, F3·F4·F10(미국·한국), F12 |

## A. 개인 저장소 (SQLite)

```mermaid
erDiagram
    transactions ||--o| feedback : "확인 결과 0~1건"
    transactions {
        TEXT transaction_id PK "UUID"
        TEXT source "personal"
        TEXT card_id "사용자 별칭"
        TEXT transaction_date "YYYY-MM-DD, 필수"
        TEXT transaction_time "HH:MM, NULL 가능"
        INTEGER hour_bucket "0~23"
        TEXT time_precision "minute 또는 day"
        REAL amount "0 이상, 필수"
        TEXT currency "필수"
        TEXT merchant_name
        TEXT merchant_address
        TEXT region "주소에서 파생"
        TEXT transaction_type "online/offline"
        TEXT transaction_status "approved/cancelled"
        INTEGER is_fraud "개인은 항상 NULL"
        REAL raw_score "분석 결과"
        REAL fraud_probability "분석 결과"
        TEXT risk_level "높음/주의/낮음/판단 보류"
        TEXT model_version
        TEXT provenance "JSON"
    }
    feedback {
        TEXT transaction_id PK "논리적 FK → transactions"
        TEXT status "확인함/사기였음, NOT NULL"
        TEXT noted_at "ISO 시각, NOT NULL"
    }
    import_log {
        TEXT imported_at
        TEXT file_sha256 "파일 내용 해시"
        INTEGER rows_saved
        INTEGER rows_error
        INTEGER rows_duplicate
    }
```
(`transactions`의 나머지 공통 열 `country`, `merchant_id`, `merchant_category`, `latitude`, `longitude`, `location_precision`, `fraud_type`은 개인 거래에서 대부분 NULL이라 그림에서 생략. 전체는 아래 표 B-1)

### 관계와 제약

| 관계·제약 | 내용 | 구현 위치 |
|---|---|---|
| `transactions` 1 : 0..1 `feedback` | 거래 하나에 확인 결과는 최대 1건 | `feedback.transaction_id` PRIMARY KEY |
| `feedback.transaction_id` → `transactions` | **논리적 FK**. SQLite FK 제약은 걸지 않고 코드로 보장: 저장된 거래 ID만 기록 허용, 거래 삭제·전체 삭제 시 함께 삭제, 덮어쓰기(`replace`) 때는 유지 | `PersonalStore.set_feedback`, `delete(keep_feedback=...)`, `wipe` |
| `import_log` | 다른 표와 관계 없음. **행 내용을 담지 않음** (해시·건수만) | `PersonalStore.log_import` |
| 필수값 | `transaction_id`, `source`, `card_id`, `transaction_date`, `time_precision`, `amount`, `currency`, `location_precision`, `provenance` | `schema.COLUMNS`의 NULL 허용 여부, `validate()` |
| 값 범위 | `source`·`time_precision`·`location_precision`·`transaction_type`·`transaction_status`·`risk_level`은 허용 값만 | `schema.ALLOWED` |
| 그 밖의 검사 | `transaction_id` 중복 금지, 금액 음수 금지, 시각이 없는데 `minute` 금지, `hour_bucket` 0~23, 좌표가 있으면 정밀도 일치 | `schema.validate()` |
| 중복 의심 (제약 아님) | 카드·날짜·시각·금액·통화·가맹점(공백 제거·소문자)·상태가 같으면 "중복 의심"으로 표시. 저장을 막지는 않음 | `personal.dup_key` |
| 민감 열 없음 | 카드번호·CVC·비밀번호 열이 스키마에 없음 | `schema.COLUMNS`, TC-SEC-03 |

## B. 연구 데이터 (Parquet 파일)

```mermaid
erDiagram
    v1_features ||--|| us_transactions : "trans_num = transaction_id"
    us_transactions ||--|| us_features_v2 : "transaction_id"
    v1_features ||--o| test_scores : "원본 Test 구간만"
    kr_transactions ||--|| kr_extra : "transaction_id"
    kr_transactions ||--|| kr_features_v2 : "transaction_id"

    v1_features {
        string trans_num PK "data/features.parquet"
        string segment "train/valid/internal_test/test"
        float amt_ratio
        int count_5min_15min_60min
        float hour_rarity
        int insufficient_history
    }
    us_transactions {
        string transaction_id PK "data/research/us/transactions.parquet"
        string segment
        string card_id "가명"
        float latitude "합성 좌표"
    }
    us_features_v2 {
        string transaction_id PK "data/research/us/features_v2.parquet"
        string segment
        float v1_features_6
        float new_features_10
    }
    test_scores {
        string trans_num PK "outputs/test_scores.parquet"
        float score_LightGBM
        float score_XGBoost
        float score_LogisticRegression
    }
    kr_transactions {
        string transaction_id PK "kr_ + 날짜|SEQ|카드KEY 해시"
        string segment "train/valid/test (분기)"
        int hour_bucket "승인시간대"
    }
    kr_extra {
        string transaction_id PK "data/research/kr/extra.parquet"
        int seq "승인SEQ"
        string region_code "시도 코드 원본"
        int is_overseas
        float card_limit
        string approval_code
        string fraud_desc
    }
    kr_features_v2 {
        string transaction_id PK "data/research/kr/features_v2.parquet"
        string segment
        string fraud_type
        float features
    }
```

| 파일 | PK | 생성 | 비고 |
|---|---|---|---|
| `data/features.parquet` | `trans_num` | `python -m src.build_data` (v1) | v1 특징 6개, 구간 |
| `data/research/us/transactions.parquet` | `transaction_id` (= `trans_num`) | `python -m src.sources.sparkov` | 공통 스키마 + `segment`. 1,852,394건 [측정] |
| `data/research/us/features_v2.parquet` | `transaction_id` | `python -m src.build_features_v2` | v1 특징은 `data/features.parquet` 값을 그대로 붙임 + 신규 10개 |
| `outputs/test_scores.parquet` | `trans_num` | `python -m src.experiments` (v1) | 원본 Test 구간 555,719건의 모델 점수. 화면 S2·S4가 읽음 |
| `data/research/kr/transactions.parquet` | `transaction_id` | `python -m src.sources.aihub_card` | [미측정] 데이터 미확보 |
| `data/research/kr/extra.parquet` | `transaction_id` | 같음 | 공통 스키마에 넣지 않은 원본 코드(시도·승인·한도 등) |
| `data/research/kr/features_v2.parquet` | `transaction_id` | `python -m src.build_features_v2` | 5·15·60분 건수는 NaN |

- 미국·한국 파일 사이에는 키 연결이 없다. 실험(E3)도 나라별로 따로 학습하고 결과 표만 나란히 놓는다
- `data/`와 `outputs/test_scores.parquet`는 용량·재배포 조건 때문에 저장소에 없고 명령으로 다시 만든다

### B-1. 공통 거래 스키마 (27개 필드) [기존: 확장설계서 표 4, `src/schema.py`]

| 필드 | 형식 | NULL | 허용 값 / 설명 |
|---|---|---|---|
| transaction_id | string | 불가 | 고유 ID (PK) |
| source | string | 불가 | us_sparkov / kr_aihub / personal |
| country | string | 가능 | US, KR, 입력값 |
| card_id | string | 불가 | 가명 해시 또는 별칭 |
| transaction_date | string | 불가 | YYYY-MM-DD |
| transaction_time | string | 가능 | HH:MM 또는 HH:MM:SS |
| hour_bucket | Int64 | 가능 | 0~23 |
| time_precision | string | 불가 | second / minute / hour / day |
| amount | float64 | 불가 | 0 이상 |
| currency | string | 불가 | 통화 코드 |
| merchant_id | string | 가능 | 가명 해시 |
| merchant_name | string | 가능 | 한국은 NULL |
| merchant_category | string | 가능 | 업종 |
| merchant_address | string | 가능 | 미국·한국은 NULL |
| region | string | 가능 | 시도 |
| latitude / longitude | float64 | 가능 | 미국만 (합성) |
| location_precision | string | 불가 | exact / synthetic_point / province / country / none |
| transaction_type | string | 가능 | online / offline |
| transaction_status | string | 가능 | approved / cancelled |
| is_fraud | Int64 | 가능 | 0/1, 개인은 NULL |
| fraud_type | string | 가능 | 한국 이상 유형 |
| fraud_probability | float64 | 가능 | Platt 보정 확률 |
| raw_score | float64 | 가능 | 보정 전 점수 |
| risk_level | string | 가능 | 높음 / 주의 / 낮음 / 판단 보류 |
| model_version | string | 가능 | 점수를 낸 모델 |
| provenance | string | 불가 | 필드별 출처 JSON (observed / derived / user_input / assumed …) |

## 기능 ↔ 데이터 대조 (누락·중복 점검)

| 기능 | 읽기 | 쓰기 | 점검 |
|---|---|---|---|
| F5·F6 | transactions (중복 확인) | transactions, import_log | 업로드 원본은 저장하지 않음 |
| F7 | transactions | transactions, feedback(삭제 연동) | |
| F8 | transactions | transactions(결과 저장 시) | feedback 읽지 않음 |
| F13 | transactions, feedback | feedback | 별도 표라 `is_fraud`와 섞이지 않음 |
| F3·F4·F10 | 연구 파일, test_scores, (개인) transactions | — | |
| F12 | features_v2 (US·KR), data/features.parquet | outputs/v2/*.csv, models/v2/* | 개인 저장소 접근 없음 |
| 중복 관리 | 위험도는 `transactions.risk_level`에 결과 저장 시에만 기록, 화면 S6 분석은 매번 다시 계산 | | 저장하지 않은 결과는 S2에 "미산출"로 보임 (의도) |
