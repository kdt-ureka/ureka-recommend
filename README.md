# ureka-recommend

[ureka-docs](https://github.com/kdt-ureka/ureka-docs)가 공통 계약 기준입니다. Python3.12·FastAPI 기반 **추천 서비스**입니다. [docs#48](https://github.com/kdt-ureka/ureka-docs/pull/48)부터 추천의 해석·검색·선택·추천 이유·보충을 recommend가 맡고, chat은 접수·상세 결합·저장·SSE·페르소나 생성을 맡습니다. 계약은 `architecture/02-chat-AI-오케스트레이션.md`와 `api/recommend-rag-v1_공통스키마.md`입니다.

## 구현 범위 (현재)

- `POST /internal/v1/recommendations`: `recommend-rag-v1` 요청 → 응답 종류(RECOMMEND·CLARIFY·OUT_OF_SCOPE)별 추천 0~3편·안내·해석 상태·metadata. search-v2와 병행하지 않습니다(직접 전환).
- 요청 검증: requestKind(CHAT·GENRE), 소문자 canonical UUID·중복 금지, 공개 조건(명시 null 거절, 러닝타임 범위), GENRE는 query=null·장르 3개 이상, 이전 해석(interpretation-v1, 최대 32KiB, 출처 키 검사, series/variety의 러닝타임 제거), targetCount=3. 위반은 400 `COMMON_INVALID_INPUT`.
- `deadlineAt`은 chat 예약시간을 뺀 **recommend 전용 마감**입니다. 지난 마감은 504 `AI_TIMEOUT`이며 서버 상한 15초도 함께 적용합니다.
- 요청 ID·`X-Internal-Token` 검증, 공통 오류 envelope은 그대로입니다.
- 응답은 chat과 같은 규칙(분기별 필수/null, M1·M3·M5 조합, 추천 항목은 `contentId`·`reason` 두 칸)으로 검증한 뒤 반환합니다. 설정하지 않은 필드는 null이 아니라 생략합니다.
- **해석 단계(실제 모드, interp-v3.2.1)**: 채팅 문장·화면 선택값·이전 해석을 설계 입력 형식(`<사용자 요청>`·`<선택 조건>`·`<이전 조건>`)으로 조립해 Gemini를 한 번 부릅니다. 설정은 temperature 0·JSON 스키마 고정·thinking 최소(`thinkingLevel: minimal`, Gemini 3 계열은 완전히 끌 수 없음)이고, 재시도는 일시 오류(429·5xx·시간 초과·연결)만 합니다. 형식 오류·안전 차단은 다시 부르지 않고 502입니다.
  - 화면 선택지 이름은 content 공개 API(API-CONTENT-001 `GET /api/content/v1/catalogs`)에서 받아 10분 동안 메모리에 보관합니다. 받지 못하면 503, 모르는 선택지는 400입니다.
  - 결과는 허용 범위 밖 값만 버리고(설계 RAG 6-1) 계약 형식(camelCase, 장르 이름 → TMDB 번호)으로 바꿉니다. 조건은 최종 수정 > 현재 문장 > 화면 > 이전 해석 순이며 출처를 남깁니다. series·variety의 러닝타임은 지우고 `ignoredConditions`에 기록합니다.
  - 되묻기는 CLARIFY, 서비스 밖은 OUT_OF_SCOPE·M3, 제목 찾기는 OUT_OF_SCOPE·TITLE_SEARCH_UNAVAILABLE로 응답합니다. 추천·이어서 고치기와 장르 추천은 `SEARCH_ENABLED`가 꺼져 있으면(기본) 503이고, 켜져 있으면 content 확장 검색(`rag.search_contents_v2`)으로 후보를 받아 선택·이유·보충까지 처리합니다.
  - 러닝타임은 모델이 화면 선택과 이전 조건을 받아 다시 쓴 결과를 따릅니다. 모델이 비운 경계는 해제로 보고 이전 값을 되살리지 않습니다(예: "시간 제한은 없애줘").
  - **한계**: 문장으로 "본 작품 제외"를 켜거나 끌 수 없습니다(예: 화면에서 켠 상태에서 "본 것도 포함해 줘"). 채택 프롬프트에 해당 칸이 없고, 시청 제외 계약은 docs#55로 정해졌고, 해석 프롬프트에 칸을 추가하는 일은 새 버전과 재평가 뒤에 합니다. 그때까지 `excludeWatched`는 화면·최종 수정·이전 해석 값만 따릅니다.
  - "모두 포함" 장르(`genresAll`)는 장르마다 번호 하나로 바꿉니다. 매체가 series·variety·tv이면 TV 번호(SF·판타지 10765, 액션·모험 10759, 전쟁 10768 등), movie이거나 매체를 정하지 않았으면 영화 대표 번호(TV 전용 장르는 TV 번호)를 씁니다. 영화·TV를 함께 찾는 조건(SF이면서 액션 등)은 번호 목록만으로 정확히 표현되지 않아 공통 스키마 보완이 필요합니다.
- **후보 선택·추천 이유·보충(아직 실제 요청에는 연결하지 않음)**: 후보 15편(관련도 10 + 유명작 5)이 주어졌을 때 3편을 고르고 이유를 쓰는 부분을 `app/candidates.py`(후보 모델·공급 인터페이스), `app/generate.py`(생성·보충 프롬프트 입력·출력), `app/select.py`(검증·대체·보충 후보 선정), `app/recommend.py`(조립)로 구현했습니다. 후보 공급자는 content 확장 검색이 준비된 뒤 후속 PR에서 붙이며, 가짜 공급자는 `tests/`에만 있습니다.
  - 생성 AI 결과는 후보 밖·중복·칸 불일치·같은 collection·둘째 유명작·제외 목록·빈 이유·너무 긴 이유를 걸러 내고 맞는 작품만 남깁니다. 3편이 안 되면 코드가 다음 관련도 후보를 정하고 AI는 그 작품의 이유만 씁니다(빈 칸 후보를 모아 **한 번의 생성 작업**으로 받습니다. 현재 단계별 시도 횟수 상한(0~4) 안에서 실제 시도 횟수를 정확히 기록하기 위한 구현상의 선택입니다). AI가 부적합이라고 답하거나 항목이 빠지거나 호출이 실패하거나 남은 시간이 부족하면 그 칸은 비우고 부족 안내를 합니다(고정 이유로 채우지 않습니다).
  - 첫 생성이 실패하거나(통신·형식 오류) 고른 작품이 모두 규칙 위반이면 점수순 관련도 2 + 유명작 1에 고정 이유를 붙인 안전 대체(M5, `aiGenerated=false`)로 응답합니다. 형식이 맞는 응답에서 AI가 아무것도 고르지 않았으면 실패가 아니라 "맞는 작품이 없다"는 판단이므로 대체·보충 없이 0편(M1)으로 끝냅니다. 보충과 안전 대체는 작품 정보(줄거리·태그·추천 상황·장르·영화 러닝타임·출연)가 하나도 없는 후보를 건너뜁니다. 추천 항목에는 근거 이름(evidence)을 넣지 않습니다(계약에서 뺐다, 이슈 #76). 이때 마감이 지났으면 대체하지 않고 504입니다. 정상 검색 0건에는 생성 AI를 부르지 않고 M1입니다.
  - 프롬프트: 지금 쓰는 버전은 `gen-v4.4`(평가 채택본 `gen-v4.1`에서 근거 규칙만 지움)와 `backfill-v2`(보충용, 생성 프롬프트의 추천 이유·안전 규칙을 그대로 재사용)입니다. 배포한 파일은 고치지 않고 새 버전 파일을 만듭니다. 버전 이력은 [`app/prompts/README.md`](app/prompts/README.md)에 있습니다.
  - 프롬프트에 들어가는 사용자 문장·작품 정보는 한 줄로 정리하고 구분자 문자를 전각으로 바꿉니다. AI가 쓴 이유·안내문도 한 줄로 정리하며 너무 길면 거절합니다(이유 500자, 안내 300자, 방어적 상한이며 계약 값이 아닙니다).
  - **실제 Gemini 확인 범위**: 실제 작품 데이터 없이 합성 후보로 요청 스키마 수용과 응답 형식, 빈 선택·부적합 판단, 후보 15편 규모 입력의 조립과 응답 계약 검증을 확인했습니다(실행 보고이며 자동 시험은 아닙니다). 추천 이유의 품질·사실 충실도, 실제 작품 데이터, 실제 모델에서 보충·안전 대체 분기가 일어나는 경우, 실제 검색, chat 연동은 확인하지 않았습니다. 실제 데이터를 쓴 확인은 후속 PR에서 실제 모드를 열기 전 관문입니다.
- 다음 단계에서 쓸 어댑터는 유지합니다: Gemini 질의 임베딩(재시도·대기), 매핑 파일 → `rag.search_contents_v2` 입력 변환, 전용 역할 검색 함수 호출.

## 상한 초과·대상 불명 안내 (이슈 #56, 공통 스키마 2절·5.1절)

- **요청 필드 `previousChangeNotApplied`(선택):** chat이 직전 완료 응답이 아래 두 안내였고 그 앞의 적용된 해석을 복원했을 때만 JSON `true`로 보냅니다. `false`·명시 null·`1`·`"true"`, 장르 추천, 이전 해석이 없거나 recommend/refine이 아닌 경우, `previousConditionNoticeCode`와 함께 온 경우는 400입니다.
- **`CONDITION_LIMIT_EXCEEDED`:** 유효한 recommend/refine 이전 해석이 있는 CHAT에서 최종 intent가 recommend/refine이고, 값을 잃지 않은 최종 조건이 해석 안 목록 각각 100개 또는 해석 전체 32,768바이트(compact UTF-8 JSON)를 넘으면 검색 없이 HTTP 200 안내로 끝냅니다. 네 미지원 조건 안내보다 먼저입니다. 이전 해석이 없거나 `clarify`이면, 그리고 되묻기·서비스 밖·제목 찾기 응답의 모델 출력이 상한을 넘으면 지금처럼 검색 전 502입니다.
- **`CONDITION_TARGET_UNSPECIFIED`:** `previousChangeNotApplied`가 있는 요청이 짧은 동의("응")이거나 대상을 말하지 않은 해제("그 조건은 빼줘", "그 조건은 빼고 코미디로 추천해 줘")면, 새 조건을 적용하지 않고 상한도 검사하지 않고 이 안내로 끝냅니다. 모델이 되묻기로 답해도 이 안내가 먼저입니다. 재시작·제목 찾기·서비스 밖은 기존 분기를 따릅니다.
- 두 안내는 이번 변경을 적용하지 않으므로 응답 해석이 요청의 `previousInterpretation`과 같습니다(누락과 명시한 빈 배열을 구분). `notice`는 null, `ignoredConditions`는 빈 배열, 실행 기록은 `interpret`만이며, 요청과 맞지 않으면 내보내지 않고 503입니다.
- `previousChangeNotApplied`가 있는 요청은 이전 해석의 조건을 지원 조건까지 모두 보존합니다. 모델이 빠뜨린 값은 되돌리고, 국가·언어 목록은 원소 단위로 합치며, 시간 경계는 filters와 effectiveConditions 어느 쪽에 있었어도 되돌립니다. 이미 있던 매체·등급·연도 같은 조건의 값을 모델이 다른 값으로 바꿔도 이전 값을 유지합니다(바꾸겠다는 말인지 모델의 변덕인지 낱말로 가를 수 없어 조건을 유지하는 쪽을 택했습니다). 새로 더한 조건은 적용합니다.
- 이 요청에서 대상으로 인정하는 해제는 두 가지입니다: 이전 해석에 실제로 남아 있는 미지원 조건 종류("제목 제외는 빼줘", 제목을 지정한 해제 포함. TV 시간 제한은 제외, 아래 참고)와 장르 이름·저장된 인물 이름("코미디는 빼줘", "배우 가는 빼줘"). 해제 동사마다 그 동사가 받는 모든 대상이 인정 대상인지 확인하고(배우와 제목 제외를 한 동사로 풀면 불명), 대상이 없는 동사가 하나라도 있거나 지시어("그 조건은 빼줘", "그 조건 없이")가 대상이거나 가리킨 제목이 저장된 제목과 맞지 않으면 변경 전체를 보류하고 대상 불명 안내를 합니다.
- **지원 조건 해제는 대상 불명으로 처리합니다(계약 합의 필요):** "시간 제한은 빼고 코미디로"(TV 시간 포함), "연도·국가·등급 조건은 빼줘", "장르 조건은 빼고", "배우 조건은 빼고"처럼 지원 조건을 이름으로 푸는 말은 아직 대상으로 인정하지 않습니다. 변경 전체를 보류해 조건이 몰래 바뀌거나 잘못 지워지지 않게 합니다. 계약 5.1절은 명시한 조건을 풀도록 정하고 있어, 이 범위는 chat 담당과 합의해 문서에 반영할 예정입니다.
- 상한(목록 각 100개, 해석 32,768바이트)은 모델 출력에서 재지 않고, 정리·중복 제거·해제·병합·정책 적용을 마친 최종 조건에서 한 번만 잽니다. 형식 오류와 상한과 별개인 해석 오류(뒤집힌 범위 등)는 상한보다 먼저 502이고, 안내 뒤 되묻기를 refine으로 바꾼 뒤의 intent로 상한 안내 여부를 정합니다.
- **알려진 한계(점검에서 확인했고 이 PR에서 더 늘리지 않습니다, #53에서 평가):**
  - 해제 동사 하나에 대상이 여럿이면 대상 위치로 판정해서 일부가 빠질 수 있습니다. 예: "시간 제한과 배우 가를 빼고 코미디로"는 시간·배우를 모두 풀고, "연도 조건과 회차 조건을 둘 다 빼고"는 회차만 풀리고 연도가 남을 수 있습니다.
  - 이미 있던 조건의 값을 바꾸겠다는 말("2010년 이후를 2020년 이후로 바꿔줘")은 적용하지 않습니다. 반대로 시간 경계는 모델이 낸 값을 그대로 받습니다(영화 90분 제한에서 모델이 120분을 내면 120분). 화면 선택·최종 수정의 시간은 이전 값보다 앞서 적용합니다.
  - 안내 코드가 있는 요청(`previousConditionNoticeCode`, #52)에서는 TV 시간 해제가 이전처럼 시간만 풀고 검색까지 갑니다. TV 시간 해제를 보류하는 것은 `previousChangeNotApplied` 경로뿐입니다.
- 판정은 안내 뒤 해제 규칙과 같은 낱말 판정입니다. "두 편 더 빼줘"처럼 "빼줘"를 제외를 더해 달라는 뜻으로 써도 해제어로 읽어 대상 불명 안내가 나갑니다(조건은 바뀌지 않음). 목록을 원소 단위로 합치므로 "한국 말고 미국으로"처럼 바꾸는 말은 이전 값을 남길 수 있고, 이미 있던 조건의 값을 바꾸겠다는 말("2020년 이후로 바꿔줘")도 이 요청에서는 적용하지 않습니다. 문장 해석을 모델에 맡기는 방식은 #53에서 평가합니다.
- **배포 순서:** chat 수신기(전송 끔) → recommend 새 필드 수신 배포·전 인스턴스 확인 → chat 전송 켬 → 같은 행 복원·전달 시험 → `CONDITION_LIMIT_NOTICE_ENABLED` 켬. 롤백은 5.1절의 3단계를 따릅니다(먼저 이 스위치를 끄고, 필드가 있는 요청의 처리는 유지).

## 명시적 제한

- **실제 모드(`MOCK_MODE=false`)의 추천·장르 추천은 `SEARCH_ENABLED`(기본 꺼짐)가 꺼져 있으면 503**입니다. 켜면 해석(또는 장르 추천의 화면 선택) → content 확장 검색 → 후보 선택·이유·보충으로 이어지는 코드가 연결돼 있지만, 실제 DB·Gemini로 확인하기 전에는 실제 검색·평가·전환을 완료로 표시하지 않습니다. 스위치가 꺼져 있으면 `/readyz`도 real 모드에서 503입니다. 해석 시험은 가짜 Gemini 응답으로 하며 실제 모델 품질은 검증하지 않았습니다.
- mock 모드는 외부 AI·DB를 부르지 않고 정해진 응답을 돌려주며 `metadata.mock=true`입니다. 추천 품질·조건 충족 검증이 아닙니다.

### mock 모드 시험용 표시어 (chat 연동 시험)

채팅 문장(query)에 아래 표시어를 넣으면 해당 응답을 돌려줍니다. 장르 추천(GENRE)은 항상 기본(3편)입니다.

| 문장에 포함 | 응답 |
|---|---|
| (없음) | RECOMMEND 3편 |
| `[mock:one]` | RECOMMEND 1편, 부족 안내 |
| `[mock:zero]` | RECOMMEND 0편, M1 |
| `[mock:fallback]` | RECOMMEND 3편, 고정 이유 대체 M5, aiGenerated=false |
| `[mock:clarify]` | CLARIFY 되묻기 |
| `[mock:out]` | OUT_OF_SCOPE, M3 |
| `[mock:title]` | OUT_OF_SCOPE, TITLE_SEARCH_UNAVAILABLE |
| `[mock:notice]` | CONDITION_NOTICE, `REFERENCE_TITLE_UNSUPPORTED`. 요청에 `previousConditionNoticeCode`가 있고 표시어가 없으면 그 코드의 같은 안내를 되풀이합니다 |

- 추천 작품은 `MOCK_CONTENT_IDS`(기본 지어낸 UUID 3개)에서 제외 목록을 뺀 순서대로 고릅니다. 제외 목록은 `excludedContentIds`(항상)와 `watchedContentIds`(선택 필드, 최종 `excludeWatched`가 true일 때만)를 합친 것입니다. 두 목록의 합집합이 1,000개를 넘으면 400입니다. 남은 수가 모자라면 부족(shortage)으로 표시합니다.
- 조건은 최종 수정 > 화면 선택 > 이전 해석 순으로 합치고 `conditionSources`에 출처를 남깁니다. 누락은 유지, 빈 배열은 해제입니다. mock은 문장을 해석하지 않으므로 '현재 문장' 단계와 filters는 비어 있습니다.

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

chat의 모의 content는 유지하고 추천 요청만 **실제 recommend 컨테이너의 mock 모드**로 보냅니다. rag-v1을 쓰는 chat(chat#36 이후)이 필요합니다. 스모크 도구는 chat fixture 이미지의 JWT 의존성을 사용해 별도 합성 이용자를 생성하고 서비스 밖 안내(`[mock:out]`)·추천 채팅·장르 추천을 확인한 뒤 정리합니다. chat 원래 Compose만으로 다시 `up -d api worker`하면 원래 모의 제공자 연결로 돌아갑니다. 이 명령은 recommend 저장소 코드를 chat에 복사하지 않습니다.

## real 모드 설정 (다음 단계용)

루트 `.env` 또는 서비스 환경에 설정합니다. 키/DSN을 Git·로그·프론트에 넣지 않습니다. 상위 폴더 `.env`는 읽지 않습니다.

| 설정 | 의미 |
|---|---|
| MOCK_MODE | 기본 true. false(실제 모드)에서는 되묻기·서비스 밖·안내 응답이 동작하고, 추천·장르 추천은 `SEARCH_ENABLED`(기본 꺼짐)가 꺼져 있으면 503 |
| SEARCH_ENABLED | 기본 false. 실제 모드에서 추천·장르 추천의 검색 연결을 켭니다. 꺼져 있으면 기존처럼 503입니다. 미지원 조건(특정 회차·TV 시간, 그리고 `REFERENCE_TITLE_SEARCH_ENABLED`로 넘기지 않는 기준 작품·제목 제외)이 남은 요청은 이 스위치와 상관없이 검색하지 않습니다. 켜면 백그라운드 점검이 시작되어 `/readyz`가 그 결과를 반영합니다. 환경 설정이라 바꾸면 재시작해야 반영됩니다 |
| CONDITION_NOTICE_ENABLED | 기본 false. 실제 모드에서 미지원 조건 안내(`CONDITION_NOTICE`) 응답을 만들지 정합니다. 모든 인스턴스가 `previousConditionNoticeCode`를 받고 chat의 전송과 복원 시험을 확인한 뒤 켭니다(공통 스키마 5.1절). 꺼져 있으면 미지원 조건이 있는 추천은 기존처럼 503입니다 |
| CONDITION_LIMIT_NOTICE_ENABLED | 기본 false(이슈 #56). `previousChangeNotApplied`가 없는 요청의 상한 초과를 `CONDITION_LIMIT_EXCEEDED` 안내로 끝낼지 정합니다. 꺼져 있으면 그런 요청은 지금처럼 값을 자르지 않고 검색 전 502입니다(5.1절 롤백 1단계). `previousChangeNotApplied`가 있는 요청은 이 스위치와 상관없이 항상 처리합니다(롤백 2단계). 모든 인스턴스가 새 필드를 받고 chat의 전송·복원 시험을 확인한 뒤 켭니다 |
| REFERENCE_TITLE_SEARCH_ENABLED | 기본 false(이슈 #80). 기준 작품("○○ 같은")과 제목 제외("○○은 빼고")를 검색 함수에 넘깁니다. 꺼져 있거나, 그 환경의 검색 함수가 두 입력을 지원한다고 알려 오지 않았거나(백그라운드 점검이 기억한 지원 조건 목록), 기준 제목이 4개 이상이거나 200자를 넘는 제목이 있으면 지금처럼 미지원 조건 안내로 끝냅니다(제목을 자르거나 한 종류만 넘기지 않습니다). 켜는 순서: chat과 recommend가 두 안내 코드를 받도록 먼저 배포 → 환경마다 DB 반영과 확인 → 이 스위치. 되돌릴 때는 이 스위치를 먼저 끄고, 두 코드를 받는 버전은 유지합니다(공통 스키마 5.1절) |
| FOLLOWUP_MARKS_ENABLED | 기본 false(이슈 #53). 후속 요청(이전 해석이 추천·조건 변경인 채팅 요청)의 해석을 "바뀐 것만 표시" 프롬프트(`interp-change-v1`)로 합니다. 모델은 이번 문장이 바꾼 조건만 표시하고 코드가 이전 조건에 적용합니다. 꺼져 있으면 후속 요청도 지금 해석(`interp-v3.2.1`)이 맡습니다. 첫 요청과 `previousChangeNotApplied`가 있는 요청은 이 스위치와 상관없이 지금 해석입니다. 켜면 후속 요청의 해석 입력 토큰이 늘어납니다(평가에서 약 2.7배). 되돌릴 때는 이 스위치만 끕니다. **알려진 동작:** 푼 시간 조건이 검색 문장에 범위로 적혀 있으면("60~120분") 범위 바로 뒤의 말로 작품의 길이인지 사건의 시간인지 가릅니다. 앞뒤 문맥까지 읽어야 하는 문장은 틀릴 수 있습니다: "60~120분 정도 지난 뒤 재회하는"은 사건의 시간인데 숫자를 지우고, "러닝타임을 60~120분 사이로 설정한"은 길이인데 남깁니다. 검색 필터는 어느 경우든 요청대로 적용되고, 달라지는 것은 의미 검색 문장의 숫자 표현입니다 |
| REFERENCE_WEIGHT | 기본 0.5. 섞은 질의 벡터에서 기준 작품 쪽의 비중(0~1). 검색 함수에 기본값이 없어 기준 제목과 항상 함께 보냅니다 |
| MOCK_CONTENT_IDS | mock 추천 작품 ID 목록(JSON, 소문자 UUID). 기본 지어낸 값 3개 |
| INTERNAL_SERVICE_TOKEN | 내부 요청 토큰. 미설정/불일치이면 검색 요청401 |
| GEMINI_API_KEY | Gemini 키(임베딩·해석 공용), SecretStr 처리 |
| GENERATION_MODEL | 해석·생성 모델, 기본 gemini-3.1-flash-lite |
| CONTENT_BASE_URL | 화면 선택지 이름을 받을 content 주소(API-CONTENT-001). 실제 모드 필수 |
| PG_DSN | content_db 검색 전용 계정의 DSN, SecretStr 처리. 검색 함수 `rag.search_contents_v2` 실행 권한만 가진 전용 계정만 넣고, 앱 공용 계정이나 표 조회·쓰기 권한이 있는 계정은 쓰지 않습니다. 실제 요청과 `/readyz` 점검은 v2만 부르며 v1 권한은 필요 없습니다. URI(`postgresql://…`)와 `key=value` 형식 모두 받습니다 |
| MAPPING_FILE | 아래 형식의 실제 검증된 매핑 JSON 경로. 이미지에 `app/mappings/genre-map-v1.json`(content V16 스냅샷 `genre-map-v1`의 장르 3개, V4의 시대 5개)이 들어 있어 서버는 `/app/app/mappings/genre-map-v1.json`을 쓸 수 있다(배포 차트가 파일을 마운트하지 못하므로). 매핑을 바꾸면 이미지를 새로 만든다. 이미지에는 `app/mappings/genre-map-v2.json`(장르 선택지 38개와 유형 조건, 아래 "매핑 v2로 바꾸기")도 들어 있다 |
| EMBEDDING_MODEL | 현재 gemini-embedding-001만 지원 |
| VECTOR_SCHEMA | pgvector 타입 설치 위치, 기본 catalog |
| MAX_ATTEMPTS | 외부 AI(임베딩·해석) 호출 최초 포함1~4회, 기본3 |
| RETRY_BASE_DELAY | 외부 AI 재시도 전 첫 대기(초) 0~1, 기본0.25. 이후 두 배씩 늘고 최대1초. 제공자가 `Retry-After`(초)를 주면 그 값을 쓰되 역시 최대1초. 대기 후 남은 기한이 없으면 기다리지 않고 실패 |
| BACKFILL_MIN_REMAINING_SECONDS | 보충 호출을 시작하기 전에 남아 있어야 하는 시간(초) 0~15 미만, 기본 0(시간이 남아 있으면 시도). 정본이 값을 정하지 않아 운영 실측 뒤 CN과 정합니다 |
| CANDIDATE_LIMIT | DB 후보 상한3~100, 기본20; 최종 카드 수와 별개 |

### 매핑 v2로 바꾸기

`genre-map-v2`는 장르 선택지를 38개로 늘리고, 검색 요청의 그룹마다 유형 조건(`content_types`)을 붙입니다. 예를 들어 "영화·드라마 → 드라마"를 고르면 유형이 `MOVIE`인 작품만 나옵니다. 계약은 ureka-docs `db/erd-v1.1/04_매핑버전_V16_계약.md`의 `genre-map-v2` 절과 검색 함수 v2 정의서 3.4절입니다.

- 이미지에는 두 파일이 함께 있습니다. 어느 쪽을 쓸지는 `MAPPING_FILE`이 정합니다: `/app/app/mappings/genre-map-v1.json` 또는 `/app/app/mappings/genre-map-v2.json`. 이 값을 바꾸기 전에는 동작이 v1 그대로입니다.
- v2 파일의 장르 항목에는 `contentTypes`(`MOVIE`·`ANIMATION`·`VARIETY`·`FACTUAL` 중 하나 이상, 중복 없음)가 있어야 하고, v1 파일에는 없어야 합니다. 어긋나면 시작할 때 준비 안 됨이 됩니다. 같은 그룹의 선택지는 유형 값이 같아야 합니다(순서는 보지 않음).
- 바꾸는 순서(계약의 "새 선택지를 여는 순서와 되돌리기"와 같습니다):
  1. 그 환경의 content DB에 `genre-map-v2`가 반영됩니다(content V22~V24). 새 선택지는 꺼진 채 들어갑니다.
  2. `MAPPING_FILE`을 v2 경로로 바꿉니다. 새 선택지를 켜기 전에 아래 두 가지가 모두 통과해야 합니다.
     - 기존 3개(드라마·스릴러·범죄)로 실제 추천 요청이 됩니다.
     - 38개 전체가 매핑 동기화 검사(매핑 파일과 DB 값 대조, 유형 값 포함. ureka-local `tools/check_mapping_sync.py`)를 통과합니다. 꺼진 선택지는 요청이 거절되어 실제 요청으로 확인할 수 없으므로, 새 선택지의 파일·DB 불일치는 이 검사로만 찾습니다.
  3. dev에서 먼저 새 선택지를 켜고, 영화·드라마의 새 13개로 실제 추천 요청을 확인합니다. 애니메이션·예능·시사·교양의 21개와 기존 가족(`…0116`)은 유형이 "준비 중"이라 켠 뒤에도 요청이 거절됩니다. 이 22개는 유형을 여는 날까지 동기화 검사로만 확인합니다.
  4. dev 확인이 끝나면 prod에서 켭니다.
- content DB에 v2가 없는 환경에서 v2 파일을 쓰면 검색이 거절되어 추천이 503이 됩니다. prod에서 새 선택지를 켠 뒤에는 v1 경로나 v2 이전 이미지로 되돌리지 않습니다(새 선택지를 고른 요청이 실패합니다).

매핑 파일은 `mappingVersion`, `policyVersion`, `embeddingProfile`, `genres`, `eras`, `activeOttProviderIds`를 갖습니다. genres는 사용자 장르 UUID → `{groupOptionId,selectedOptionId,mediaTypes,mustGenreIds,anyGenreIds}`(v2 매핑은 여기에 `contentTypes`가 더해짐), eras는 시대 선택지 UUID → `{from,to}`(실제 날짜 `YYYY-MM-DD`, from <= to, 양끝 포함) 또는 `{"noPreference": true}`입니다. 후자는 "상관없어요"처럼 구간이 없는 선택지로, 날짜 구간을 만들지 않고 시대 가산점을 끕니다(ERD v1.1: 상관없어요는 조건 없음). 구체적인 시대와 함께 고르면 구체적인 시대만 반영합니다. 두 형식을 섞거나 모르는 키·true가 아닌 값(`1` 포함)·없는 날짜가 있으면 앱이 시작할 때 설정 오류로 드러나고(준비 안 됨), 요청에 매핑에 없는 시대가 오면 503입니다. 장르 항목도 시작할 때 전부 검사합니다(장르 키는 요청과 같은 소문자 UUID, 정해진 다섯 필드(v2 매핑은 `contentTypes`까지 여섯)만, 두 ID는 UUID, 매체는 movie·tv 중 중복 없이 하나 이상, 장르 번호는 중복 없는 1 이상 정수이고 anyGenreIds는 하나 이상, 같은 groupOptionId끼리 표기·매체·mustGenreIds가 같고, 같은 selectedOptionId는 anyGenreIds도 같음). activeOttProviderIds는 중복 없는 소문자 UUID 목록이어야 합니다. 선택지·OTT 개수 상한은 요청 하나의 제한이라 파일 전체에는 적용하지 않습니다. 틀리면 그 장르를 고르지 않아도 시작할 때 준비 안 됨입니다(readyz 점검 입력에는 장르가 없어 예전에는 그 장르를 고른 요청에서야 드러났습니다). 시대 선택을 쓰는 사용자(온보딩의 시기 선택)가 있으므로 운영 매핑에는 content의 ERA 선택지 5개가 모두 있어야 합니다. embeddingProfile은 docs의 model/dimension/document_format/query_task/document_task를 그대로 사용합니다. 임의의 production UUID나 재정렬 정책을 생성하지 않습니다. 미확보/불일치 매핑은503으로 실패합니다.

`/readyz`는 mock 모드와 real 모드를 구분합니다. real 모드는 `SEARCH_ENABLED`가 켜져 있고 설정(DB 주소·Gemini 키·내부 토큰·content 주소·매핑 파일·임베딩 모델)이 맞고, 백그라운드 점검(고정 벡터로 v2 검색 함수를 최소 한도로 호출해 버전·정책·프로필·지원 조건 목록을 확인)이 아래 기준을 만족할 때만 200입니다. 매핑 파일은 앱 시작 뒤 한 번 읽어 고정하고 점검과 실제 검색이 같은 내용을 쓰므로, 매핑을 바꾸면 재시작해야 합니다. `/readyz` 요청은 DB를 부르지 않고 점검 결과만 읽습니다.

- **점검 주기:** 성공하면 30초 뒤, 실패하면 5초에서 시작해 연속 실패마다 2배(5·10·20·30초, 30초 상한)로 늘려 다시 점검합니다. 모든 대기에 ±20% 편차를 주고 첫 점검도 0~5초 안에서 분산해, 여러 Pod가 같은 순간에 DB를 부르지 않게 합니다. 검색 함수는 후보를 1개만 달라고 해도 비용이 실제 검색과 거의 같아서(content V19), 아래 숫자는 서버 규모에서 시간을 재기 전의 임시 값입니다.
- **실패의 두 종류:** 일시적 실패는 마지막 성공이 90초 안이면 연속 2회까지 봐주고 3회째에 준비 안 됨입니다. 일시적 실패는 시간 초과(내장 시간 초과와 드라이버가 보고한 연결 시간 초과)와 DB가 재시도 가능하다고 알린 상태(연결 없음·끊김, 종료 중, 접속 불가, 접속 수 초과)뿐입니다. 그 밖은 모두 확인하는 즉시 준비 안 됨이고 다음 성공까지 풀리지 않습니다: 기능 누락, 정책·매핑·임베딩 프로필 불일치, 잘못된 응답 형식, 실행 권한 상실, 원인을 확인할 수 없는 연결 오류(잘못된 주소·소켓 경로, DNS, TLS, 인증 전 오류, 연결 거부, 프로토콜 위반), 알 수 없는 오류. 그래서 DB가 완전히 내려가 연결이 거부되면 그 즉시 준비 안 됨입니다. 공개 응답은 어느 경우든 503 하나입니다.
- **시간 기준(대략):** 점검 한 번이 3초(상한) 걸린다고 하면 첫 일시적 실패가 끝난 때부터 3회째 실패가 끝날 때까지 최대 약 24초, 마지막 성공부터는 최대 약 63초입니다. DB가 복구된 뒤 다음 점검까지는 대기 한 번의 상한인 최대 약 36초(편차 포함)를 기다리고, 이미 시작한 점검이 실패로 끝나면 그 남은 시간이 더해지며, 200은 성공한 점검이 끝나야 나옵니다. 마지막 성공이 90초를 넘으면 어떤 경우에도 준비 안 됨입니다.
- 모든 Pod가 동시에 준비 안 됨이 되면 DB가 필요 없는 되묻기·서비스 밖 응답도 트래픽을 받지 못합니다. 이 운영 정책은 CN과 따로 정합니다.
- readiness가 외부 키의 실제 유료 호출·검색 품질 검증을 대신하지는 않습니다.

임베딩 REST 형식·1024차원 정규화는 [Gemini 공식 문서](https://ai.google.dev/gemini-api/docs/embeddings)를 따릅니다. 실제 키와 검색 데이터가 없어 라이브 임베딩·실제 RAG 품질은 아직 검증하지 않았습니다.

## Langfuse 추적과 프롬프트 등록 (이슈 #61, 기본 꺼짐)

Gemini를 부를 때마다 숫자와 버전을 [Langfuse](https://langfuse.com)에 남길 수 있습니다. 서비스 동작은 바뀌지 않습니다.

| 설정 | 의미 |
|---|---|
| LANGFUSE_ENABLED | 기본 false. 꺼져 있으면 langfuse 라이브러리를 가져오지도 않고 외부로 아무것도 보내지 않습니다. 환경 설정이라 바꾸면 재시작해야 반영됩니다 |
| LANGFUSE_PUBLIC_KEY · LANGFUSE_SECRET_KEY | Langfuse 프로젝트 키, SecretStr 처리. 비어 있으면 스위치를 켜도 보내지 않습니다 |
| LANGFUSE_BASE_URL | 기본 `https://cloud.langfuse.com`(유럽). 프로젝트를 만든 지역의 주소를 넣습니다: 미국 `https://us.cloud.langfuse.com`, 일본 `https://jp.cloud.langfuse.com`. 지역이 다르면 인증이 실패합니다 |
| LANGFUSE_CAPTURE_TEXT | 기본 false. true면 사용자 질문(요청 기록)과 해석 호출의 모델 출력 원문도 함께 보냅니다. 로컬·평가에서 프롬프트를 볼 때만 켭니다. `LANGFUSE_ENABLED`가 꺼져 있으면 쓰이지 않습니다 |
| LANGFUSE_ENVIRONMENT | 선택. Langfuse 화면에서 환경을 나눠 보는 이름(소문자·숫자·`_`·`-`, 예: `local`, `dev`, `prod`) |

- **보내는 것:** 단계 이름(interpret·generate·backfill·embed), 프롬프트 버전, 모델 이름, 시도 횟수, 지연, 토큰 수, 오류 코드, 요청 ID, 요청 종류, HTTP 상태. 같은 요청 ID의 호출은 한 추적으로 묶입니다.
- **기본으로 보내지 않는 것:** 사용자 문장과 모델 출력. `LANGFUSE_CAPTURE_TEXT=true`일 때만 사용자 질문과 해석 호출의 모델 출력 원문을 보냅니다(추천 이유 생성·보충의 출력은 켜도 보내지 않습니다).
- **문장 스위치를 켰을 때 실리는 범위:** 모델 출력은 검증·가공 전 원문입니다. 모델이 뽑은 조건(`filters`)이 들어 있고, 모델이 입력(이전 대화 조건 포함)을 되풀이하면 그 내용도 그대로 실립니다. 그래서 실제 사용자 문장이 있는 환경에서는 켜지 않습니다. 서버 이미지에는 `langfuse`가 없어 서버에서는 켜도 나가지 않습니다. 문장은 글자로만 보냅니다. Langfuse SDK는 기록 값에서 data URI(`data:…;base64,…`)를 찾으면 풀어서 파일로 따로 올리는데, 문장 스위치가 켜져 있으면 클라이언트를 만드는 동안만 이 기능을 끕니다(SDK가 만들 때 한 번 읽는 `LANGFUSE_MEDIA_UPLOAD_ENABLED`를 잠시 `false`로 두고 원래 값으로 되돌립니다). 꺼진 것이 확인되지 않으면 문장 스위치는 경고만 남기고 동작하지 않습니다. 여기까지는 서비스가 보내는 쪽의 이야기입니다. Langfuse 클라우드는 받은 값이 data URI면 자체적으로 파일로 저장하고 참조(`@@@langfuseMedia…`)로 바꿔 보여 줍니다(2026-11-27 실제 프로젝트에서 확인). 서비스는 이를 막지 않습니다. 로컬·평가의 시험 문장에는 그런 값이 없다고 보고 허용한 동작이며, 파일로 저장된 것의 보존·접근·삭제는 Langfuse의 미디어 정책을 따릅니다(따로 확인하지 않았습니다).
- **추적 코드가 직접 싣지 않는 것:** 프롬프트 본문(시스템 지시문), 코드가 조립한 모델 입력 블록, 코드가 만든 최종 검색 명세. 추적 코드(`app/observability.py`)는 이 값들을 인자로 받지 않습니다. Langfuse로 나가는 통로는 이 코드 전용이고(프로세스 공용 OpenTelemetry 통로에 붙이지 않음), Langfuse SDK가 직접 만든 기록만 내보냅니다. 같은 프로세스에 다른 LLM 계측 라이브러리를 추가해도 그쪽이 모은 내용은 이 통로로 나가지 않습니다.
- **응답과의 관계:** 기록을 만들고 갱신하는 일은 요청을 처리하는 흐름 안에서 일어나는 메모리 작업입니다. Langfuse로 보내는 일은 뒤에서 모아서 하고, 요청 처리 중에는 전송을 기다리지 않습니다. 추적 코드 안의 오류는 로그만 남기고 응답 내용과 오류 코드를 바꾸지 않습니다. 시험으로 확인한 범위는 Langfuse 주소가 닫혀 있을 때(연결 거부)와 SDK 호출이 실패할 때입니다. 기록을 만드는 데 드는 시간 자체는 따로 재지 않았습니다.
- **종료:** 서버를 끌 때 남은 기록을 5초 동안만 보냅니다. 그 안에 못 보낸 기록은 버리고, 끝나지 않은 전송이 프로세스 종료를 붙잡지 않습니다(전송 하나가 8초 걸리는 상황으로 시험). 종료 절차를 거치지 않고 프로세스가 죽으면 남은 기록은 사라집니다.
- **로컬·평가 전용입니다:** `langfuse`는 개발용 의존성(`requirements-dev.txt`)이라 서버 이미지에는 들어가지 않습니다. 로컬 개발 환경(가상 환경에서 띄운 서버, 평가 실행)에서만 켤 수 있습니다. 패키지가 없는 곳(서버 이미지 포함)에서 스위치를 켜면 경고 로그만 남기고 추적 없이 서비스합니다. 서버에서 켤 계획은 지금 없고, 켜기로 하면 의존성을 실행용으로 옮기고 CN과 통신·키·메모리를 정해야 합니다.
- **프롬프트 등록:** 정본은 저장소 파일(`app/prompts/*.txt`)이고 서비스는 Langfuse에서 프롬프트를 받아 쓰지 않습니다. `python -m app.prompt_sync --list`는 로컬 프롬프트와 해시만 출력하고(네트워크 없음), 인자 없이 실행하면 Langfuse와 비교만 하며, `--apply`를 붙이면 Langfuse에 없는 버전을 만든 뒤 다시 읽어 본문이 같은지 확인합니다. 버전 이름(예: `interp-v3.2.1`)을 라벨로 씁니다. 비교한 시점에 같은 버전 이름의 본문이 다르면 그 실행은 아무것도 만들지 않고 실패로 끝납니다. 여러 프롬프트를 만들다 중간에 실패하면 앞서 만든 것은 남고, 다시 돌리면 남은 것만 만듭니다.
- **프롬프트 등록의 쓰기 절차(운영 규칙):** 비교와 생성은 따로 일어납니다. 동시에 두 번 돌리거나 그 사이에 화면에서 등록하면 같은 라벨의 버전이 둘 생기고 라벨이 나중 것으로 옮겨 갈 수 있으며, 도구는 이를 막지 못하고 두 실행 모두 성공으로 끝날 수 있습니다. 그래서 `--apply`는 recommend 담당자 한 사람이 main에 병합된 커밋에서만 돌리고, Langfuse 화면에서 `recommend-*` 프롬프트를 손으로 만들거나 라벨을 옮기지 않습니다. 사람이 지키는 규칙이며 도구가 강제하지 않습니다. 절차를 벗어나 라벨이 바뀌면 다음 비교(인자 없이 실행, 누구나 가능)가 `conflict`와 종료 코드 1로 알려 줍니다. 서비스는 저장소 파일을 읽으므로 그동안에도 동작은 바뀌지 않습니다. 쓰는 사람이 늘면 쓰기 경로를 하나(예: main 병합 때의 CI)로 옮깁니다.
- **확인 범위:** 자동 시험은 메모리 내보내기, 닫힌 주소, 느린 내보내기, 가짜 Langfuse 클라이언트로 확인합니다. 실제 Langfuse 프로젝트 연결(추적 표시, 프롬프트 라벨 수용, 동시 등록 때의 실제 결과)은 자동 시험에 없습니다.

## 의존성 갱신·협업

pyproject.toml이 선언 기준이고 requirements 두 파일은 Linux/Python3.12 도구로 생성합니다. 해시는 손으로 수정하지 않습니다.

```sh
docker build -f Dockerfile.tools -t ureka-recommend-tools:local .
docker run --rm -v "$PWD:/workspace" ureka-recommend-tools:local
```

이슈·작업 브랜치·PR·승인을 거쳐 main으로 병합합니다. 실제 배포·운영 키·content migration/검색 함수 게시 작업은 포함하지 않습니다.


로컬 Python3.12 가상 환경도 지원합니다. 커밋된 고정 파일로 설치하고 선언에서 의존성을 다시 풀지 않습니다.

```sh
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --require-hashes -r requirements-dev.txt
python -m pip install --no-deps -e .
```

main 병합 시 CI가 이미지를 ECR에 게시합니다(태그 `sha-<커밋>`, digest는 실행 요약과 image-ref artifact). 이 작업은 기존 이미지 게시·검사 설정을 유지하며 Kubernetes 배포는 후속입니다.

내부 인증 환경변수는 `INTERNAL_SERVICE_TOKEN`을 사용합니다. 기존 `INTERNAL_TOKEN`은 전환 기간에만 대체값으로 허용하며 사용 시 값 없이 폐기 예정 경고를 기록합니다. 두 변수가 함께 있으면 새 변수가 우선하며, 새 변수가 빈 값이어도 이전 값으로 대체하지 않습니다. HTTP 헤더 `X-Internal-Token`은 유지합니다.

## 평가

- 검색 평가(모델 호출 없음), 관련도 판정·끝까지 실행·추천 이유 판정(이 셋은 Gemini 호출이 유료이고 승인한 횟수 안에서만 전송), 채점(모델 호출 없음)은 [eval/README.md](eval/README.md)를 봅니다. 평가 데이터와 결과는 저장소에 넣지 않습니다.
