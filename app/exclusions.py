"""질문에서 뺀 나라·원어(해석의 제외 칸 `countriesNone`·`languagesNone`, 이슈 #90, 공통 스키마 3절, docs #160).

두 해석 경로(`interpret.py`의 전체 조건 다시 쓰기, `followup.py`의 바뀐 것만 표시)가 함께 쓰는 코드 규칙이다.
모델이 무엇을 뺐는지 정하고, 이 모듈은 계약의 규칙만 지킨다.

- 같은 코드가 포함 칸과 제외 칸에 함께 있으면 안 된다. 이번 질문이 말한 쪽을 남긴다. 한 질문 안에서 양쪽에 나오면
  제외 쪽을 따른다(빼 달라는 말은 포함 목록을 좁히는 정정이다). 이전 조건 합치기가 끝난 최종 해석에 적용한다.
- 빼고 나서 목록이 비면 그 칸을 생략한다(출처는 최종 필터에서 다시 만들어지므로 함께 사라진다).
- 검색 함수 v2는 이 필터를 받지 않는다. 검색 입력에서만 빼고 해석에는 남긴다(`retrieval.build_spec`, L-245).
"""

# (포함 칸, 제외 칸): 계약의 camelCase 이름
PAIRS = (("countries", "countriesNone"), ("languages", "languagesNone"))
FIELDS = tuple(excluded for _, excluded in PAIRS)
# 모델 출력의 이름(snake_case) → 계약의 이름. 두 프롬프트가 같은 이름을 쓴다
WIRE = {"countries_none": "countriesNone", "lang_none": "languagesNone"}
# 중국어를 빼면 광둥어도 뺀다. 작품 표의 원어 코드는 광둥어가 cn이라(검색 가능 작품 434편) zh만 빼면 광둥어 작품이
# 남는다(공통 스키마 3절: 어떤 코드를 넣을지는 recommend가 정한다). 진단에서 모델은 1/3 경로에서만 cn을 함께 냈다
CHINESE, CANTONESE = "zh", "cn"


def codes(values: object, upper: bool) -> list[str]:
    """모델이 낸 코드 목록을 정리한다. 두 글자 영문만 남기고(나라는 대문자, 원어는 소문자) 중복을 뺀다.

    다른 값은 그 값만 버린다(포함 칸의 정리 `interpret.clean`과 같은 규칙).
    """
    if not isinstance(values, list):
        return []
    out = []
    for value in values:
        if not isinstance(value, str):
            continue
        code = value.strip()
        if len(code) == 2 and code.isascii() and code.isalpha():
            out.append(code.upper() if upper else code.lower())
    return list(dict.fromkeys(out))


def carry(filters: dict, previous_filters: dict) -> dict:
    """이전 해석의 제외 칸을 이어받는다(모델이 제외 칸을 보지 못한 경로: 스위치가 꺼진 지금 해석의 refine).

    이번 결과에 이미 같은 칸이 있으면 둘을 합친다.
    """
    out = dict(filters)
    for name in FIELDS:
        before = previous_filters.get(name) or []
        if before:
            out[name] = list(dict.fromkeys([*before, *(out.get(name) or [])]))
    return out


def resolve(filters: dict, previous_filters: dict, *, model_sees_exclusions: bool) -> dict:
    """포함 칸과 제외 칸의 겹침을 정리하고 빈 칸을 생략한다(계약 3절, 5.1절 처리 순서 ②).

    `model_sees_exclusions`는 모델이 제외 칸을 보고 쓸 수 있는 프롬프트였는가다(첫 질문 interp-v3.3, 변경 표시
    interp-change-v1.1). 그 경로에서 이전 제외를 푸는 일은 모델이 맡는다: 변경 표시는 근거가 통과한 `release`로,
    조건 전체를 다시 쓰는 첫 질문은 이전 제외가 없다. 그래서 겹친 코드는 언제나 제외 쪽이 남는다("한국과 일본 영화 중
    일본 건 빼고"에서 모델이 이미 있는 일본 제외를 다시 표시하지 않아도, PR #97 리뷰·L-260). "일본 영화로 바꿔 줘"는
    모델이 일본 제외를 `release`로 풀어 여기 오기 전에 겹침이 없다.
    모델이 제외 칸을 못 보는 경로(코드가 `carry`로 이전 제외를 이어받음)는 모델이 풀 방법이 없다. 거기서만 이번 질문이
    새로 포함에 넣었고(이전 포함에 없음) 제외는 이전부터 있던 코드의 포함 쪽이 남는다. 그 밖에는 제외 쪽이 남는다.
    새로 시작한 요청은 `previous_filters`에 빈 사전을 넘긴다(이전 조건은 버려졌다).

    이번 질문이 원어 제외에 zh를 새로 넣으면 cn(광둥어)을 함께 넣는다. 이전부터 zh가 있던 대화에서는 더하지 않는다
    (사용자가 광둥어만 풀었으면 그대로 둔다).
    """
    out = dict(filters)
    languages_out = list(out.get("languagesNone") or [])
    newly_chinese = CHINESE in languages_out and CHINESE not in (previous_filters.get("languagesNone") or [])
    if newly_chinese and CANTONESE not in languages_out:
        out["languagesNone"] = [*languages_out, CANTONESE]
    for included, excluded in PAIRS:
        inc = list(out.get(included) or [])
        exc = list(out.get(excluded) or [])
        both = set(inc) & set(exc)
        if both:
            before_inc = set(previous_filters.get(included) or [])
            before_exc = set(previous_filters.get(excluded) or [])
            include_wins = (
                set()
                if model_sees_exclusions
                else {code for code in both if code not in before_inc and code in before_exc}
            )
            inc = [code for code in inc if code not in both or code in include_wins]
            exc = [code for code in exc if code not in include_wins]
        for name, value in ((included, inc), (excluded, exc)):
            if value:
                out[name] = value
            else:
                out.pop(name, None)
    return out


def apply_marks(filters: dict, added: dict, released: dict) -> dict:
    """변경 표시 경로의 제외 칸 표시를 적용한다. 해제가 먼저, 그다음 더하기(`revise.apply`와 같은 순서).

    `released`의 값이 None이면 그 칸 전체를 푼다.
    """
    out = dict(filters)
    for name in FIELDS:
        value = list(out.get(name) or [])
        if name in released:
            gone = released[name]
            value = [] if gone is None else [code for code in value if code not in gone]
        value = list(dict.fromkeys([*value, *added.get(name, [])]))
        if value:
            out[name] = value
        else:
            out.pop(name, None)
    return out
