"""사용자에게 나가는 고정 문구. 정본: ureka-docs architecture/02 3절(M1·M5)."""

# M5: 생성 실패·전체 위반 때 고정 이유로 대체한 결과의 이유
FALLBACK_REASON = "요청 조건에 가까운 작품이에요."
# chat이 0편이면 M1("조건에 맞는 작품을 찾지 못했어요.")을 먼저 붙인다. notice는 M1을 되풀이하지 않는다.
ZERO_NOTICE = "조건을 조금 넓혀서 다시 찾아볼까요?"
CLARIFY_NOTICE = "어떤 분위기나 상황에서 볼 작품을 찾으세요?"


def shortage_notice(count: int) -> str:
    """1~2편일 때 부족 안내(ureka-ai-docs 프롬프트 전략 6-1의 M2 예시와 같은 문장)."""
    return f"조건에 맞는 작품이 {count}편뿐이에요."


# 3편 응답에 무시된 조건(예: 드라마·예능의 러닝타임)이 있을 때 붙이는 정책 안내. 정본에 문구가 없어 새로 둔 것이다.
IGNORED_RUNTIME_NOTICE = "드라마·예능은 러닝타임 조건을 적용하지 못했어요."
