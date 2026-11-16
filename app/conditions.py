"""공개 조건 병합 (docs#48 2절: finalOverrides > 현재 문장 > 화면 선택 > 이전 해석).

누락은 유지, 빈 배열은 해제다. 한쪽 러닝타임 경계만 바뀌어 범위가 뒤집히면 낮은 우선순위의 반대쪽 경계를 버린다.
"""

RUNTIME_KEYS = ("minRuntimeMinutes", "maxRuntimeMinutes")


def merge(layers: list[tuple[dict, str]]) -> tuple[dict, dict]:
    """낮은 우선순위부터 (조건, 출처) 목록을 받아 (effectiveConditions, conditionSources)를 만든다."""
    effective: dict = {}
    sources: dict = {}
    for layer, source in layers:
        for key, value in layer.items():
            if value == []:
                effective.pop(key, None)
                sources.pop(f"effectiveConditions.{key}", None)
                continue
            effective[key] = value
            sources[f"effectiveConditions.{key}"] = source
            if key in RUNTIME_KEYS:
                low, high = effective.get(RUNTIME_KEYS[0]), effective.get(RUNTIME_KEYS[1])
                if low is not None and high is not None and low > high:
                    other = RUNTIME_KEYS[1] if key == RUNTIME_KEYS[0] else RUNTIME_KEYS[0]
                    effective.pop(other)
                    sources.pop(f"effectiveConditions.{other}")
    return effective, sources
