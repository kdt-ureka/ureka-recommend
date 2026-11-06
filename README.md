# ureka-recommend

> 공통 기준 문서(요구사항·API 계약·ERD·아키텍처·개발 규칙)는 [kdt-ureka/ureka-docs](https://github.com/kdt-ureka/ureka-docs)에 있습니다. 이 저장소 문서와 다르면 ureka-docs가 기준입니다. Docker 등 공통 가이드는 [ureka-docs/guides](https://github.com/kdt-ureka/ureka-docs/tree/main/guides)를 봅니다.

Ureka 추천 서비스의 FastAPI 초기 실행 환경입니다. 현재 추천은 fixtures 기반 mock SSE만 구현되어 있습니다. Gemini 호출·pgvector 검색·실제 추천 파이프라인은 미구현입니다.

## 실행 방식

로컬 가상 환경 개발과 Docker 검증을 함께 지원합니다. AI팀의 기존 로컬 개발 방식을 유지하며 Docker 사용을 필수로 강제하지 않습니다. 실제 추천 파이프라인과 업무 API는 후속 구현입니다.

### A. 로컬 개발 — 기존 방식

팀 공통 버전은 Python 3.12입니다. 로컬 가상 환경과 Docker를 3.12로 맞춥니다. `.python-version`은 버전 관리 도구용 안내 파일이며 Python을 자동 설치하지 않습니다.

최초 의존성 고정 파일 생성 전에는 기존처럼 개발 의존성을 설치할 수 있습니다.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

가상 환경에서 검사할 때는 다음 명령을 사용합니다.

```sh
python -m ruff check .
python -m ruff format --check .
python -m pytest -q
```

초기 이관의 서식 정리가 필요하면 `python -m ruff check --select I --fix app tests`와 `python -m ruff format app tests`를 실행합니다. 이 명령은 파일을 수정하므로 diff를 확인합니다. .venv는 커밋하지 않습니다. Docker와 로컬 서버를 동시에 같은 호스트 포트로 실행하지 않습니다.

### B. Docker 검증·실행

requirements.txt와 requirements-dev.txt를 생성해 커밋한 뒤에는 다음 명령으로 검사·테스트·서버 실행을 할 수 있습니다. 로컬 Python이나 .venv는 필요하지 않습니다.

```sh
docker build -t ureka-recommend:local .
docker run --rm --name ureka-recommend-check -p 127.0.0.1:8000:8000 ureka-recommend:local
```

빌드 중 ruff check·ruff format --check·pytest를 실행합니다. 하나라도 실패하면 빌드가 중단됩니다. 런타임에는 실행 의존성과 app 코드만 포함하며 테스트 도구·실제 .env·키는 복사하지 않습니다. 컨테이너는 비root 사용자로 실행합니다. 종료는 Ctrl+C로 합니다. 실제 통과 결과는 PR에 기록합니다.

### 공통 의존성 고정 파일

pyproject.toml이 의존성 선언의 기준이며 requirements.txt와 requirements-dev.txt에는 실행·개발 의존성의 버전과 해시를 기록합니다. 최초 생성 또는 의존성 변경 시 담당자가 갱신하고 함께 커밋합니다. 모든 팀원이 도구 컨테이너를 사용할 필요는 없습니다.

로컬 가상 환경에서 생성하는 방법:

```sh
python -m pip install "pip-tools==7.6.2"
python -m piptools compile --generate-hashes --output-file=requirements.txt pyproject.toml
python -m piptools compile --generate-hashes --extra=dev --constraint=requirements.txt --output-file=requirements-dev.txt pyproject.toml
```

Python을 로컬에 설치하지 않고 생성하는 선택 방법:

```sh
docker build -f Dockerfile.tools -t ureka-recommend-tools:local .
docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp -v "$PWD:/workspace" ureka-recommend-tools:local
```

도구 컨테이너는 Linux/Python 3.12에서 고정 파일을 생성합니다. 파일은 현재 저장소에 저장됩니다. 이 방식은 의존성 생성 도구이며 서버 실행 방식이 아닙니다. 이후 고정된 개발 의존성을 설치해 서식을 검사합니다. 최초 이관 서식 정리가 필요하면 위 ruff 수정 명령을 사용하고 diff를 확인합니다.

고정 파일이 커밋된 후 로컬 개발자는 가상 환경에서 아래처럼 동일 버전 목록으로 설치합니다.

```sh
python -m pip install --require-hashes -r requirements-dev.txt
python -m pip install --no-deps -e .
```

생성 환경에 따라 조건부 의존성이 달라질 수 있습니다. 팀 공통 Python 버전과 잠금 파일 생성 환경을 정하고 macOS 로컬·Linux Docker 양쪽에서 검증해야 합니다. 호환되지 않는 경우 임의로 고정 버전을 풀지 않고 공통 생성 환경 또는 환경별 파일 정책을 조정합니다. pyproject.toml만 변경하고 requirements 파일 갱신을 빠뜨리지 않습니다.

### 환경 변수

mock 기본 실행에는 .env가 없어도 됩니다. `MOCK_MODE=true`이면 키·DB 없이 fixtures 응답을 사용합니다.

로컬에서 환경 파일을 사용할 때:

```sh
cp .env.example .env
```

프로젝트 루트 .env만 읽고 상위 폴더의 .env는 공유하지 않습니다. Docker에서는 필요한 값만 전달합니다.

```sh
docker run --rm --name ureka-recommend-check --env-file .env -p 127.0.0.1:8000:8000 ureka-recommend:local
```

기존 확인용 컨테이너를 먼저 종료한 뒤 실행합니다. .env는 커밋하거나 이미지에 복사하지 않습니다. 브라우저 직접 호출이 필요한 로컬 개발에서만 CORS_ORIGINS에 정확한 프런트 origin 목록을 지정합니다. 예: ["http://localhost:5173","http://127.0.0.1:5173"]. 운영에서는 백엔드가 호출하는 내부 API를 기본으로 하며 CORS 허용은 인증을 대신하지 않습니다.

## API 검증

```sh
curl -fsS http://localhost:8000/healthz
curl -fsS http://localhost:8000/readyz
curl -N -H 'Content-Type: application/json' -d '{"question":"비 오는 날 볼 영화","scenario":"ok-3"}' http://localhost:8000/internal/recommend
```

| 경로 | 현재 동작 |
|---|---|
| GET /healthz | 프로세스 응답 `{"status":"ok"}` |
| GET /readyz (mock) | `{"status":"ok","mode":"mock"}`, HTTP 200 |
| GET /readyz (real) | pipeline 미구현을 나타내는 HTTP 503. 키·DB가 있어도 ready로 표시하지 않음 |
| POST /internal/recommend | mock: accepted → delta… → result → done. 오류 시 accepted → error |

mock scenario: ok-3, ok-2, ok-1, zero, out-of-scope, not-movie, error. 실제 모드의 추천 호출은 NOT_IMPLEMENTED 오류 이벤트를 반환합니다. SSE 연결 HTTP 200만으로 추천 성공을 판단하지 않습니다. 실제 Gemini·DB 연결 검증은 수행하지 않습니다.

## 이관과 협업 기준

원본: https://github.com/rayquaza410/todayone-ai · revision `5f75d3eb4ee765e6dd7ddb61a477499ff727a6a3`의 recommender/. 프런트와 응답 스키마는 공식 API 계약에 맞춰 함께 정리해야 합니다. 원본 docs에 언급된 프롬프트 파일은 현재 이관 대상에 존재하지 않아 포함하지 않습니다. 데이터 스키마·CSV·적재 코드는 복사하지 않습니다.

작업 브랜치 → PR → main을 사용하고 develop은 두지 않습니다. dev/prod는 GitOps 환경별 설정으로 구분하며 main 병합은 prod 배포를 뜻하지 않습니다. /internal/recommend는 외부 Ingress에 노출하지 않습니다. CI/ECR·Kubernetes 배포는 후속 구성입니다.

## 채팅 서비스 연동 (API 명세서 v2 internal)

채팅 서비스(ureka-chat)가 부르는 경로는 명세 v2 internal 탭의 두 개입니다. `app/internal_v2.py`에 있고 지금은 mock 모드의 고정 응답입니다.

| 경로 | 뜻 |
|---|---|
| `POST /internal/v1/persona-profiles` | INT-REC-002. 취향으로 페르소나 이름·소개·지침을 만든다 |
| `POST /internal/v1/recommendations` | INT-REC-001. 대화와 취향으로 추천 작품 ID와 이유를 돌려준다 (JSON 1회) |

- 두 경로는 `X-Internal-Token` 헤더가 `INTERNAL_SERVICE_TOKEN`과 같아야 합니다. 값이 비어 있으면 모두 401입니다(EKS NetworkPolicy 차단 확인 전까지 유지).
- 요청·응답 모양은 ureka-chat의 `docs/recommendation-contract.md`와 같습니다. 제외 목록(`excludedContentIds`)에 있는 작품은 돌려주지 않습니다.
- mock이 돌려주는 작품 ID는 `MOCK_CONTENT_IDS`이고 기본값은 콘텐츠 서비스 임시 데이터(seed.sql)의 4편입니다.
- 기존 `POST /internal/recommend`(SSE mock)는 그대로 두었습니다. 실제 파이프라인이 생기면 두 경로를 함께 정리합니다.
