"""AI 호출 수·시도 횟수·토큰 수 지표(이슈 #116).

recommend가 직접 부른 AI 호출(해석·추천 이유·보충·임베딩·이어 가는지 묻는 보조 호출)을 세어
`GET /internal/v1/metrics`로 내보낸다.
지표 이름은 chat과 같다(`ohp_llm_calls_total`, `ohp_llm_attempts_total`, `ohp_llm_tokens_total`).

- 값은 프로세스 메모리에 둔다. recommend는 자체 DB가 없다. 파드가 다시 시작하면 0이 되고, 파드마다 따로 센다
  (수집하는 쪽에서 파드별 값을 더한다. chat은 모든 파드가 같은 DB 합계를 내보내므로 묶는 방식이 다르다).
- 실제로 보낸 호출만 센다. 키가 없거나 마감이 이미 지나 한 번도 보내지 못한 호출(시도 0)은 세지 않는다.
- 토큰은 제공자가 응답에 알려 준 값만 더한다. 응답이 없는 시도(시간 초과·연결 오류)는 더하지 않고 추정하지 않는다.
  응답은 왔지만 형식이 틀려 버린 호출은 실패로 세고, 그 응답이 알려 준 토큰은 더한다. 청구 금액과 같지 않다.
- 라벨은 정해진 값만 쓴다. 사용자 문장, 요청 ID, 모델 이름, 프롬프트 버전은 넣지 않는다.
"""

from fastapi import FastAPI

# 이전 인물·기준 작품을 이어 가는지 묻는 보조 호출(이슈 #125). 해석과 함께 보내지만 따로 센다
SUBJECT_CHECK = "subject_check"
STAGES = ("interpret", "generate", "backfill", "embed", SUBJECT_CHECK)
OTHER = "other"  # 위 단계가 아닌 이름으로 부른 호출. 라벨 값이 늘어나지 않게 하나로 묶는다
OUTCOMES = ("success", "failure")
# 답을 받기 전에 끝난 보조 호출: 해석이 끝난 뒤 정한 시간 안에 답이 없어 거뒀거나, 답을 쓰지 않을 요청이라 거뒀거나,
# 요청이 취소되거나 마감이 지났다. 보냈으므로 세지만 보조 호출의 실패가 아니다. 실패율 알림에 넣지 않게 결과 이름을
# 따로 둔다. 대개 응답 전이라 토큰이 없다(응답을 받은 직후에 거둔 드문 경우는 그 응답이 알려 준 토큰을 더한다).
# 보조 호출 단계에만 있다
DISCARDED = "discarded"
TOKEN_TYPES = ("input", "output")
MAX_VALUE = 1_000_000_000  # 한 호출에서 받아들이는 값의 상한. 넘는 값은 잘못된 응답으로 보고 더하지 않는다


def _count(value: object) -> int:
    """더할 수 있는 값(0 이상의 정수)만 돌려준다. 모르는 값(null)과 불린·실수·음수는 0이다."""
    return value if type(value) is int and 0 <= value <= MAX_VALUE else 0


class LlmMetrics:
    """(단계, 결과)별 누계. 이벤트 루프 한 곳에서만 고치므로 잠금을 두지 않는다."""

    def __init__(self) -> None:
        # 처음부터 0으로 내보낸다. 첫 호출 뒤에야 줄이 생기면 수집기가 그 첫 증가를 세지 못한다
        self.rows: dict[tuple[str, str], dict[str, int]] = {
            (stage, outcome): self._zero() for stage in STAGES for outcome in OUTCOMES
        }
        self.rows[(SUBJECT_CHECK, DISCARDED)] = self._zero()

    @staticmethod
    def _zero() -> dict[str, int]:
        return {"calls": 0, "attempts": 0, "input": 0, "output": 0}

    def record(self, stage: str, ok: bool, execution: dict | None, outcome: str | None = None) -> None:
        """호출 하나를 더한다. execution은 `metadata.execution` 한 단계 형식(attempts·inputTokens·outputTokens)이다.

        outcome은 성공·실패가 아닌 결과 이름이다. 지금은 보조 호출 단계의 `discarded`만 받는다. 그 밖의 값은 무시하고
        ok로 센다(라벨 값이 늘어나지 않게).
        """
        execution = execution or {}
        attempts = _count(execution.get("attempts"))
        if attempts == 0:
            return
        name = stage if stage in STAGES else OTHER
        if outcome == DISCARDED and name == SUBJECT_CHECK:
            key = (name, DISCARDED)
        else:
            key = (name, "success" if ok else "failure")
        row = self.rows.setdefault(key, self._zero())
        row["calls"] += 1
        row["attempts"] += attempts
        row["input"] += _count(execution.get("inputTokens"))
        row["output"] += _count(execution.get("outputTokens"))

    def render(self) -> str:
        """Prometheus 글 형식. 지표 하나의 줄은 그 TYPE 줄 아래에 모은다."""
        rows = sorted(self.rows.items())
        lines = ["# TYPE ohp_llm_calls_total counter"]
        lines += [f'ohp_llm_calls_total{{stage="{s}",outcome="{o}"}} {row["calls"]}' for (s, o), row in rows]
        lines.append("# TYPE ohp_llm_attempts_total counter")
        lines += [f'ohp_llm_attempts_total{{stage="{s}",outcome="{o}"}} {row["attempts"]}' for (s, o), row in rows]
        lines.append("# TYPE ohp_llm_tokens_total counter")
        lines += [
            f'ohp_llm_tokens_total{{stage="{s}",outcome="{o}",type="{kind}"}} {row[kind]}'
            for (s, o), row in rows
            for kind in TOKEN_TYPES
        ]
        return "\n".join(lines) + "\n"


def of(app: FastAPI) -> LlmMetrics:
    """앱의 집계기. 없으면 만든다(시작 절차를 거치지 않는 시험에서도 쓸 수 있게)."""
    metrics = getattr(app.state, "llm_metrics", None)
    if not isinstance(metrics, LlmMetrics):
        metrics = app.state.llm_metrics = LlmMetrics()
    return metrics


def record(app: FastAPI, stage: str, ok: bool, execution: dict | None, outcome: str | None = None) -> None:
    """호출 하나를 더한다. 지표 때문에 추천이 실패하지 않게, 여기서 난 오류는 삼킨다."""
    try:
        of(app).record(stage, ok, execution, outcome)
    except Exception:  # noqa: BLE001
        pass
