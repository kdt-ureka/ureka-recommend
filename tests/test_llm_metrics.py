"""AI 호출·토큰 지표 시험(이슈 #116). Gemini·임베딩·content·DB는 모두 가짜이고 합성 값만 쓴다(외부 호출 없음)."""

import asyncio
from datetime import UTC, datetime, timedelta

import httpx
import pytest
from fastapi.testclient import TestClient

from app import llm_metrics
from app.config import Settings, get_settings
from app.embedding import embed
from app.errors import SearchError
from app.genai import generate_json
from app.main import app
from tests.test_interpret import gemini_reply
from tests.test_plot_search import ASK, TOP3, find_reply, plot_output, post, valid, world  # noqa: F401
from tests.test_rag_api import TOKEN, body

METRICS_TOKEN = "synthetic-metrics-token"
PATH = "/internal/v1/metrics"
VECTOR = [1.0] + [0.0] * 1023


def settings(**changes):
    return Settings(_env_file=None, gemini_api_key="synthetic", max_attempts=3, retry_base_delay=0, **changes)


def bare_app():
    application = type("App", (), {})()
    application.state = type("State", (), {})()
    application.state.genai_sleep = lambda seconds: asyncio.sleep(0)
    application.state.embedding_sleep = lambda seconds: asyncio.sleep(0)
    return application


def deadline(seconds=5.0):
    return datetime.now(UTC) + timedelta(seconds=seconds)


def call(application, handler, label=("interpret", "v-test"), until=None):
    application.state.genai_transport = httpx.MockTransport(handler)
    coroutine = generate_json(
        application, settings(), "system", "user", {"type": "object"}, until or deadline(), label=label
    )
    return asyncio.run(coroutine)


def call_embed(application, handler, until=None):
    application.state.embedding_transport = httpx.MockTransport(handler)
    return asyncio.run(embed(application, settings(), "합성 검색 문장", until or deadline(), "req-metrics"))


def row(application, stage, outcome):
    return llm_metrics.of(application).rows[(stage, outcome)]


def ok(request):
    return gemini_reply({"answer": "합성"})  # usageMetadata: 입력 900, 출력 60


# ------------------------------------------------------------------ 집계


def test_every_stage_starts_at_zero_so_the_first_call_is_counted_by_the_collector():
    text = llm_metrics.LlmMetrics().render()
    for stage in ("interpret", "generate", "backfill", "embed", "subject_check"):
        for outcome in ("success", "failure"):
            assert f'ohp_llm_calls_total{{stage="{stage}",outcome="{outcome}"}} 0\n' in text
            assert f'ohp_llm_tokens_total{{stage="{stage}",outcome="{outcome}",type="input"}} 0\n' in text
    assert 'stage="other"' not in text and 'type="total"' not in text
    # 거둔 보조 호출(discarded)은 보조 호출 단계에만 있다
    assert 'ohp_llm_calls_total{stage="subject_check",outcome="discarded"} 0\n' in text
    assert text.count('outcome="discarded"') == 4  # 호출 1, 시도 1, 토큰 2줄


def test_a_discarded_call_is_counted_apart_from_failures_only_for_the_subject_check():
    metrics = llm_metrics.LlmMetrics()
    sent = {"attempts": 1, "inputTokens": None, "outputTokens": None}
    metrics.record("subject_check", False, sent, llm_metrics.DISCARDED)
    assert metrics.rows[("subject_check", "discarded")]["calls"] == 1
    assert metrics.rows[("subject_check", "failure")]["calls"] == 0
    metrics.record("interpret", False, sent, llm_metrics.DISCARDED)  # 다른 단계는 이 결과 이름을 받지 않는다
    assert metrics.rows[("interpret", "failure")]["calls"] == 1 and ("interpret", "discarded") not in metrics.rows
    metrics.record("subject_check", True, sent, "late")  # 모르는 결과 이름은 ok로 센다
    assert metrics.rows[("subject_check", "success")]["calls"] == 1 and ("subject_check", "late") not in metrics.rows


def test_successful_generation_counts_one_call_and_its_tokens():
    application = bare_app()
    call(application, ok)
    assert row(application, "interpret", "success") == {"calls": 1, "attempts": 1, "input": 900, "output": 60}
    assert row(application, "interpret", "failure")["calls"] == 0


def test_retried_call_is_one_call_with_every_attempt():
    application = bare_app()
    replies = [httpx.Response(503), httpx.Response(429), ok(None)]
    call(application, lambda request: replies.pop(0), label=("generate", "v-test"))
    assert row(application, "generate", "success") == {"calls": 1, "attempts": 3, "input": 900, "output": 60}


def test_call_without_a_reply_is_a_failure_with_no_tokens():
    application = bare_app()
    with pytest.raises(SearchError):
        call(application, lambda request: httpx.Response(503), label=("backfill", "v-test"))
    assert row(application, "backfill", "failure") == {"calls": 1, "attempts": 3, "input": 0, "output": 0}
    assert row(application, "backfill", "success")["calls"] == 0


def test_unusable_reply_is_a_failure_that_still_adds_the_tokens_it_reported():
    application = bare_app()
    with pytest.raises(SearchError) as error:
        call(application, lambda request: gemini_reply({"answer": "합성"}, finish="SAFETY"))
    assert error.value.status == 502
    assert row(application, "interpret", "failure") == {"calls": 1, "attempts": 1, "input": 900, "output": 60}


def test_call_that_was_never_sent_is_not_counted():
    application = bare_app()
    with pytest.raises(SearchError):
        call(application, ok, until=deadline(-1))  # 마감이 이미 지나 한 번도 보내지 않는다
    with pytest.raises(SearchError):
        call_embed(application, lambda request: httpx.Response(200, json={}), until=deadline(-1))
    assert all(value["calls"] == 0 for value in llm_metrics.of(application).rows.values())


def test_call_cut_off_by_the_request_deadline_is_a_failure():
    application = bare_app()

    async def slow(request):
        await asyncio.sleep(5)
        return ok(request)

    async def run():
        application.state.genai_transport = httpx.MockTransport(slow)
        async with asyncio.timeout(0.05):  # app/main.py가 요청 전체에 거는 마감과 같은 방식(취소)
            await generate_json(application, settings(), "system", "user", {"type": "object"}, deadline(30))

    with pytest.raises(TimeoutError):
        asyncio.run(run())
    assert row(application, "other", "failure") == {"calls": 1, "attempts": 1, "input": 0, "output": 0}


def test_unknown_stage_name_is_grouped_as_other():
    application = bare_app()
    call(application, ok, label=("req-123-사용자 문장", "v-test"))
    text = llm_metrics.of(application).render()
    assert 'ohp_llm_calls_total{stage="other",outcome="success"} 1\n' in text
    assert "req-123" not in text and "사용자" not in text


def test_embedding_counts_attempts_and_adds_tokens_only_when_the_reply_has_them():
    application = bare_app()
    plain = {"embedding": {"values": VECTOR}}
    replies = [httpx.Response(503), httpx.Response(200, json=plain)]
    call_embed(application, lambda request: replies.pop(0))
    assert row(application, "embed", "success") == {"calls": 1, "attempts": 2, "input": 0, "output": 0}
    with_usage = {**plain, "usageMetadata": {"promptTokenCount": 12}}
    call_embed(application, lambda request: httpx.Response(200, json=with_usage))
    assert row(application, "embed", "success") == {"calls": 2, "attempts": 3, "input": 12, "output": 0}
    with pytest.raises(SearchError):
        call_embed(application, lambda request: httpx.Response(503))
    assert row(application, "embed", "failure") == {"calls": 1, "attempts": 3, "input": 0, "output": 0}


def test_embedding_reply_that_fails_the_vector_check_still_adds_its_tokens():
    """응답은 왔지만 벡터가 쓸 수 없는 경우(PR #117 리뷰). 토큰은 검사보다 먼저 더한다."""
    application = bare_app()
    short = {"embedding": {"values": [1.0, 0.0]}, "usageMetadata": {"promptTokenCount": 12}}
    with pytest.raises(SearchError) as error:
        call_embed(application, lambda request: httpx.Response(200, json=short))
    assert error.value.status == 502
    assert row(application, "embed", "failure") == {"calls": 1, "attempts": 1, "input": 12, "output": 0}
    assert row(application, "embed", "success") == {"calls": 0, "attempts": 0, "input": 0, "output": 0}
    # 내보내는 지표 줄에도 실패 쪽 토큰으로 나온다
    text = llm_metrics.of(application).render()
    assert 'ohp_llm_tokens_total{stage="embed",outcome="failure",type="input"} 12\n' in text
    assert 'ohp_llm_tokens_total{stage="embed",outcome="success",type="input"} 0\n' in text
    assert 'ohp_llm_calls_total{stage="embed",outcome="failure"} 1\n' in text


def test_embedding_adds_the_tokens_of_every_reply_it_received():
    """형식이 틀린 응답 뒤 다시 보내 성공하면 두 응답의 토큰을 모두 더한다. 200이 아닌 응답은 읽지 않는다."""
    application = bare_app()
    broken = {"usageMetadata": {"promptTokenCount": 5}}  # embedding 칸이 없어 다시 보낸다
    good = {"embedding": {"values": VECTOR}, "usageMetadata": {"promptTokenCount": 12}}
    replies = [
        httpx.Response(200, json=broken),
        httpx.Response(503, json={"usageMetadata": {"promptTokenCount": 99}}),
        httpx.Response(200, json=good),
    ]
    call_embed(application, lambda request: replies.pop(0))
    assert row(application, "embed", "success") == {"calls": 1, "attempts": 3, "input": 17, "output": 0}
    # 끝까지 쓸 수 있는 응답을 받지 못하면 실패이고, 받은 응답들의 토큰은 실패 쪽에 더한다
    with pytest.raises(SearchError):
        call_embed(application, lambda request: httpx.Response(200, json=broken))
    assert row(application, "embed", "failure") == {"calls": 1, "attempts": 3, "input": 15, "output": 0}


@pytest.mark.parametrize("value", [None, True, 1.5, -1, "7", 10**12])
def test_values_that_cannot_be_added_count_as_zero(value):
    metrics = llm_metrics.LlmMetrics()
    metrics.record("interpret", True, {"attempts": 1, "inputTokens": value, "outputTokens": value})
    assert metrics.rows[("interpret", "success")] == {"calls": 1, "attempts": 1, "input": 0, "output": 0}
    metrics.record("interpret", True, {"attempts": value})
    assert metrics.rows[("interpret", "success")]["calls"] == 1


def test_recording_never_raises_into_the_request():
    application = bare_app()
    application.state.llm_metrics = llm_metrics.LlmMetrics()
    application.state.llm_metrics.rows = None  # 집계가 깨져 있어도 호출한 쪽은 영향받지 않는다
    llm_metrics.record(application, "interpret", True, {"attempts": 1})


# ------------------------------------------------------------------ 주소와 인증


@pytest.fixture
def served():
    def start(**changes):
        config = Settings(_env_file=None, internal_service_token=TOKEN, **changes)
        app.dependency_overrides[get_settings] = lambda: config
        app.state.llm_metrics = llm_metrics.LlmMetrics()
        return TestClient(app)

    yield start
    app.dependency_overrides.clear()
    if hasattr(app.state, "llm_metrics"):
        delattr(app.state, "llm_metrics")
    get_settings.cache_clear()


@pytest.mark.parametrize(
    "headers",
    [
        {},
        {"Authorization": "Bearer wrong-token"},
        {"Authorization": METRICS_TOKEN},
        {"Authorization": f"bearer {METRICS_TOKEN}"},
        {"Authorization": f"Bearer {TOKEN}"},
        {"X-Internal-Token": TOKEN},
        {"X-Internal-Token": METRICS_TOKEN},
        {"Authorization": "Bearer 한글".encode()},  # 글자가 ASCII 밖이어도 500이 아니라 401
    ],
)
def test_metrics_need_the_metrics_token_as_bearer(served, headers):
    client = served(recommend_metrics_token=METRICS_TOKEN)
    response = client.get(PATH, headers=headers)
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "AUTH_UNAUTHORIZED"
    assert "ohp_llm" not in response.text


@pytest.mark.parametrize("given", ["", "Bearer ", f"Bearer {METRICS_TOKEN}"])
def test_metrics_are_closed_when_the_token_is_not_configured(served, given):
    client = served()
    assert client.get(PATH, headers={"Authorization": given}).status_code == 401


def test_metrics_token_does_not_open_the_recommendation_endpoint(served):
    client = served(recommend_metrics_token=METRICS_TOKEN)
    response = client.post(
        "/internal/v1/recommendations", json=body(), headers={"Authorization": f"Bearer {METRICS_TOKEN}"}
    )
    assert response.status_code == 401


def test_metrics_page_is_prometheus_text_and_absent_from_the_api_schema(served):
    client = served(recommend_metrics_token=METRICS_TOKEN)
    response = client.get(PATH, headers={"Authorization": f"Bearer {METRICS_TOKEN}"})
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain; version=0.0.4")
    lines = response.text.splitlines()
    assert response.text.endswith("\n") and all(lines)
    types = [line for line in lines if line.startswith("#")]
    assert types == [
        "# TYPE ohp_llm_calls_total counter",
        "# TYPE ohp_llm_attempts_total counter",
        "# TYPE ohp_llm_tokens_total counter",
    ]
    # 지표 하나의 줄은 그 TYPE 줄 바로 아래에 모여 있다
    for name in ("ohp_llm_calls_total", "ohp_llm_attempts_total", "ohp_llm_tokens_total"):
        start = lines.index(f"# TYPE {name} counter") + 1
        block = lines[start : start + sum(line.startswith(name + "{") for line in lines)]
        assert block and all(line.startswith(name + "{") for line in block)
    assert METRICS_TOKEN not in response.text and TOKEN not in response.text
    assert PATH not in app.openapi()["paths"]


def test_mock_mode_serves_zeros(served):
    client = served(recommend_metrics_token=METRICS_TOKEN, mock_mode=True)
    assert (
        client.post("/internal/v1/recommendations", json=body(), headers={"X-Internal-Token": TOKEN}).status_code == 200
    )
    text = client.get(PATH, headers={"Authorization": f"Bearer {METRICS_TOKEN}"}).text
    values = [line.rsplit(" ", 1)[1] for line in text.splitlines() if not line.startswith("#")]
    assert values and set(values) == {"0"}


def test_starting_the_app_resets_the_counters(served):
    client = served(recommend_metrics_token=METRICS_TOKEN)
    app.state.llm_metrics.record("interpret", True, {"attempts": 1})
    with client:  # 시작 절차(lifespan)를 거치면 0부터 다시 센다
        text = client.get(PATH, headers={"Authorization": f"Bearer {METRICS_TOKEN}"}).text
    assert 'ohp_llm_calls_total{stage="interpret",outcome="success"} 0\n' in text


# ------------------------------------------------------------------ 요청 하나를 끝까지


def test_one_request_shows_each_stage_it_called(world):  # noqa: F811
    fake, client = world([plot_output(), find_reply(*TOP3)], recommend_metrics_token=METRICS_TOKEN)
    app.state.llm_metrics = llm_metrics.LlmMetrics()
    try:
        data = valid(post(client, body(query=ASK)))
        assert len(data["recommendations"]) == 3
        text = client.get(PATH, headers={"Authorization": f"Bearer {METRICS_TOKEN}"}).text
    finally:
        delattr(app.state, "llm_metrics")
    assert 'ohp_llm_calls_total{stage="interpret",outcome="success"} 1\n' in text
    assert 'ohp_llm_calls_total{stage="embed",outcome="success"} 1\n' in text
    assert 'ohp_llm_calls_total{stage="generate",outcome="success"} 1\n' in text
    assert 'ohp_llm_calls_total{stage="backfill",outcome="success"} 0\n' in text
    assert 'ohp_llm_tokens_total{stage="interpret",outcome="success",type="input"} 900\n' in text
    assert 'ohp_llm_tokens_total{stage="generate",outcome="success",type="output"} 60\n' in text
    # 응답에 담긴 실행 기록의 토큰 수와 같다(같은 값을 두 번 세거나 빠뜨리지 않는다)
    execution = data["metadata"]["execution"]
    assert execution["interpret"]["inputTokens"] == 900 and execution["generate"]["outputTokens"] == 60
    assert ASK not in text and "무전기" not in text
