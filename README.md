# ureka-recommend

[ureka-docs](https://github.com/kdt-ureka/ureka-docs)가 공통 계약 기준입니다. 이번 변경은 [docs PR #18](https://github.com/kdt-ureka/ureka-docs/pull/18)에 의존합니다. Python3.12·FastAPI 기반 **검색 전담 서비스**이며 해석·답변·페르소나 생성은 chat이 담당합니다.

## 구현 범위

- `POST /internal/v1/recommendations`: `recommend-search-v2` JSON 요청 → candidates/evidence/metadata. 일반 대화·사용자 답변·추천 이유는 생성하지 않습니다.
- 요청 ID·X-Internal-Token 검증, 공통 오류 envelope, 요청의 남은 기한과 서버 최대15초 적용.
- 검색 함수의 SQLSTATE `22023`은 JSON DETAIL의 `domain_code`를 허용 목록으로 분류합니다. `INVALID_SEARCH_INPUT`, `UNKNOWN_OR_INACTIVE_OPTION`, `NO_ACTIVE_SELECTED_PROVIDER`는 HTTP400으로 반환하고, 매핑·정책·임베딩 프로파일·데이터 귀속 오류는 해당 고정 코드와 HTTP503으로 반환합니다. 알 수 없는 코드/상세·연결 오류는 기존503, 취소·시간 초과는 기존504 `AI_TIMEOUT`을 유지합니다. 권한42501은 원문 없이 고정 진단 코드로 기록하며 SQL·DSN·원본 DETAIL은 응답/일반 로그에 복사하지 않습니다.
- Gemini 질의 임베딩 어댑터: `gemini-embedding-001`, RETRIEVAL_QUERY, 1024차원·finite·L2 정규화. 외부 실패만 기본 최대3회, 설정상 최대4회(최초 포함), 성공 즉시 종료. SDK 자동 재시도 없음.
- 버전 있는 매핑 파일 → 분류별 OR/그룹 내부 조건·시대 구간·활성 OTT·제외 목록 변환.
- content_db의 전용 역할로 `rag.search_contents_v1` 호출. 함수 밖에서 원본 테이블을 직접 조회하거나 DDL을 실행하지 않습니다. 남은 기한에 맞춰 연결·statement timeout을 적용합니다.
- DB가 반환한 정책·매핑·임베딩 프로파일·개수·유일성·제외 ID·정렬을 검증하고 그 순서에서 최대3편을 선택합니다. 새로운 재정렬 공식을 임의로 만들지 않습니다.
- 구 `/internal/recommend` SSE 및 해석/답변 목업은 제거했습니다. 브라우저는 chat의 외부 API/SSE를 사용합니다. recommend에 CORS를 설치하지 않습니다.

## 명시적 제한

기본 mock 모드는 합성 ID만 반환하며 `metadata.mock=true`로 표시합니다. 실제 임베딩·검색·정확도·사용자 조건 충족 검증이 아닙니다. 운영용 매핑 파일·검색 정책·검색 함수·활성 벡터/데이터·최소 DB 권한은 별도 인계와 통합 검증이 필요합니다.

현행 `rag-search-v1`에 없는 러닝타임·상황·기분 조건은 real 모드에서 503으로 거절합니다. 조용히 무시하거나 정상0건으로 바꾸지 않습니다. 해당 조건 지원은 검색 계약/정책 확정 후 추가해야 합니다. 원문 해석은 chat이 수행합니다.

## 로컬 실행과 검사

```sh
docker compose up -d --build api
docker compose --profile test build test
docker compose --profile test run --rm test
```

단독 모의 API는 127.0.0.1:8000입니다. Compose의 내부 토큰은 합성 환경 전용 고정값이며 실제 비밀값이 아닙니다. 테스트는 전용 `ureka_recommend_test` DB만 초기화합니다. PostgreSQL 컨테이너는 tmpfs이므로 삭제 시 테스트 데이터가 사라집니다.

```sh
docker build -t ureka-recommend:local .
docker run --rm --entrypoint /opt/test-venv/bin/ruff ureka-recommend:test check .
docker run --rm --entrypoint /opt/test-venv/bin/pip ureka-recommend:test check
```

이미지 빌드에서는 명시적 테스트 DB가 없으면 DB 테스트를 skip합니다. 위 Compose 테스트와 CI는 PostgreSQL18을 제공하여 DB 테스트도 실행합니다. **DB 테스트의 vector 타입/검색 함수는 합성 대체물**입니다. 실제 PostgreSQL 드라이버·바인딩·취소·함수 호출을 검증하며 실제 pgvector 검색·인덱스·재정렬 품질 검증을 뜻하지 않습니다.

전용 정적 타입 검사/coverage 도구는 구성되지 않았습니다. Ruff와 pytest, 해시 고정 의존성 설치를 사용합니다.

## chat과 실제 HTTP 연결

저장소를 같은 상위 폴더에 둡니다. chat의 로컬 환경이 준비된 상태에서:

```sh
docker compose -f ../ureka-chat/compose.yaml -f compose.chat.yaml up -d --build api worker
docker compose -f ../ureka-chat/compose.yaml -f compose.chat.yaml run --rm -e PYTHONPATH=/workspace -v "$PWD/tests/smoke_chat.py:/tmp/smoke_recommend_chat.py:ro" fixture-token python /tmp/smoke_recommend_chat.py
```

chat의 모의 AI/content는 유지하고 검색 요청만 **실제 recommend 컨테이너의 mock 모드**로 보냅니다. 스모크 도구는 chat fixture 이미지의 JWT 의존성을 사용해 별도 합성 이용자를 생성하고 일반 대화·RAG·장르 추천을 확인한 뒤 정리합니다. chat 원래 Compose만으로 다시 `up -d api worker`하면 원래 모의 제공자 연결로 돌아갑니다. 이 명령은 recommend 저장소 코드를 chat에 복사하지 않습니다.

## real 모드 준비

루트 `.env` 또는 서비스 환경에 설정합니다. 키/DSN을 Git·로그·프론트에 넣지 않습니다. 상위 폴더 `.env`는 읽지 않습니다.

| 설정 | 의미 |
|---|---|
| MOCK_MODE | 기본 true, 실제 검색은 false |
| INTERNAL_SERVICE_TOKEN | 내부 요청 토큰. 미설정/불일치이면 검색 요청401 |
| GEMINI_API_KEY | 임베딩 제공자 키, SecretStr 처리 |
| PG_DSN | content_db 검색 전용 계정의 DSN, SecretStr 처리. 검색 함수 `rag.search_contents_v1` 실행 권한만 가진 전용 계정만 넣고, 앱 공용 계정이나 표 조회·쓰기 권한이 있는 계정은 쓰지 않습니다 |
| MAPPING_FILE | 아래 형식의 실제 검증된 매핑 JSON 경로 |
| EMBEDDING_MODEL | 현재 gemini-embedding-001만 지원 |
| VECTOR_SCHEMA | pgvector 타입 설치 위치, 기본 catalog |
| MAX_ATTEMPTS | 외부 임베딩 호출 최초 포함1~4회, 기본3 |
| RETRY_BASE_DELAY | 임베딩 재시도 전 첫 대기(초) 0~1, 기본0.25. 이후 두 배씩 늘고 최대1초. 제공자가 `Retry-After`(초)를 주면 그 값을 쓰되 역시 최대1초. 대기 후 남은 기한이 없으면 기다리지 않고 실패 |
| CANDIDATE_LIMIT | DB 후보 상한3~100, 기본20; 최종 카드 수와 별개 |

매핑 파일은 `mappingVersion`, `policyVersion`, `embeddingProfile`, `genres`, `eras`, `activeOttProviderIds`를 갖습니다. genres는 사용자 장르 UUID → `{groupOptionId,selectedOptionId,mediaTypes,mustGenreIds,anyGenreIds}`, eras는 UUID → `{from,to}`(ISO 날짜)입니다. embeddingProfile은 docs의 model/dimension/document_format/query_task/document_task를 그대로 사용합니다. 임의의 production UUID나 재정렬 정책을 생성하지 않습니다. 미확보/불일치 매핑은503으로 실패합니다.

`/readyz`는 mock 모드와 real 모드를 구분합니다. real 모드는 키·DSN·매핑·검색 함수 실행 권한 확인 전503입니다. readiness가 외부 키의 실제 유료 호출·검색 품질 검증을 대신하지는 않습니다.

임베딩 REST 형식·1024차원 정규화는 [Gemini 공식 문서](https://ai.google.dev/gemini-api/docs/embeddings)를 따릅니다. 실제 키와 검색 데이터가 없어 라이브 임베딩·실제 RAG 품질은 아직 검증하지 않았습니다.

## 의존성 갱신·협업

pyproject.toml이 선언 기준이고 requirements 두 파일은 Linux/Python3.12 도구로 생성합니다. 해시는 손으로 수정하지 않습니다.

```sh
docker build -f Dockerfile.tools -t ureka-recommend-tools:local .
docker run --rm -v "$PWD:/workspace" ureka-recommend-tools:local
```

이슈·작업 브랜치·PR·승인을 거쳐 main으로 병합합니다. 이 구현 PR은 docs PR #18의 계약 승인을 선행 조건으로 명시합니다. 실제 배포·운영 키·content migration/검색 함수 게시 작업은 포함하지 않습니다.


로컬 Python3.12 가상 환경도 지원합니다. 커밋된 고정 파일로 설치하고 선언에서 의존성을 다시 풀지 않습니다.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes -r requirements-dev.txt
python -m pip install --no-deps -e .
```

main 병합 시 CI가 이미지를 ECR에 게시합니다(태그 `sha-<커밋>`, digest는 실행 요약과 image-ref artifact). 이 작업은 기존 이미지 게시·검사 설정을 유지하며 Kubernetes 배포는 후속입니다.

내부 인증 환경변수는 `INTERNAL_SERVICE_TOKEN`을 사용합니다. 기존 `INTERNAL_TOKEN`은 전환 기간에만 대체값으로 허용하며 사용 시 값 없이 폐기 예정 경고를 기록합니다. 두 변수가 함께 있으면 새 변수가 우선하며, 새 변수가 빈 값이어도 이전 값으로 대체하지 않습니다. HTTP 헤더 `X-Internal-Token`은 유지합니다.
