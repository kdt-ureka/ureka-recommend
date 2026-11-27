"""프롬프트 동기화 도구(app.prompt_sync) 시험(이슈 #61). Langfuse는 가짜 클라이언트로 대신한다."""

import sys
from types import SimpleNamespace

from app import prompt_sync
from app.generate import BACKFILL_SYSTEM, BACKFILL_VERSION, GEN_SYSTEM, GEN_VERSION
from app.interpret import PROMPT, PROMPT_VERSION


class Missing(Exception):
    pass


class FakeLangfuse:
    def __init__(self, stored=None):
        self.stored = dict(stored or {})  # (이름, 라벨) -> 본문
        self.created = []

    def get_prompt(self, name, *, label, type, cache_ttl_seconds):
        assert type == "text" and cache_ttl_seconds == 0  # 캐시된 옛 값으로 비교하지 않는다
        if (name, label) not in self.stored:
            raise Missing()
        return SimpleNamespace(prompt=self.stored[(name, label)])

    def create_prompt(self, **fields):
        self.created.append(fields)
        self.stored[(fields["name"], fields["labels"][0])] = fields["prompt"]


def test_local_prompts_are_the_files_the_service_uses():
    prompts = {p.name: p for p in prompt_sync.local_prompts()}
    assert set(prompts) == {"recommend-interpret", "recommend-generate", "recommend-backfill"}
    assert (prompts["recommend-interpret"].version, prompts["recommend-interpret"].text) == (PROMPT_VERSION, PROMPT)
    assert (prompts["recommend-generate"].version, prompts["recommend-generate"].text) == (GEN_VERSION, GEN_SYSTEM)
    assert (prompts["recommend-backfill"].version, prompts["recommend-backfill"].text) == (
        BACKFILL_VERSION,
        BACKFILL_SYSTEM,
    )
    assert "{GENRES}" in prompts["recommend-interpret"].text  # 채우기 전 원문을 올린다


def test_missing_versions_are_created_once_with_version_label_and_hash():
    client = FakeLangfuse()
    prompts = prompt_sync.local_prompts()
    planned = prompt_sync.plan(client, prompts, Missing)
    assert [state for _, state in planned] == ["create", "create", "create"]
    assert prompt_sync.apply(client, planned, "abc123") == 3
    first = client.created[0]
    assert first["name"] == "recommend-interpret" and first["labels"] == [PROMPT_VERSION] and first["type"] == "text"
    assert first["config"]["sha256"] == prompts[0].sha256 and first["commit_message"] == "abc123"
    # 다시 돌리면 아무것도 만들지 않는다
    again = prompt_sync.plan(client, prompts, Missing)
    assert [state for _, state in again] == ["same", "same", "same"]
    assert prompt_sync.apply(client, again, "abc123") == 0 and len(client.created) == 3


def test_same_version_name_with_different_text_changes_nothing():
    prompts = prompt_sync.local_prompts()
    client = FakeLangfuse({(prompts[0].name, prompts[0].version): prompts[0].text + " 몰래 고친 문장"})
    planned = prompt_sync.plan(client, prompts, Missing)
    assert [state for _, state in planned] == ["conflict", "create", "create"]
    assert prompt_sync.apply(client, planned, "abc123") == 0 and client.created == []


def test_other_errors_are_not_treated_as_missing():
    class Down(FakeLangfuse):
        def get_prompt(self, name, **fields):
            raise ConnectionError("langfuse is down")

    try:
        prompt_sync.plan(Down(), prompt_sync.local_prompts(), Missing)
    except ConnectionError:
        return
    raise AssertionError("연결 오류를 '없음'으로 보고 새 버전을 만들면 안 된다")


def test_failure_in_the_middle_leaves_earlier_prompts_and_a_rerun_creates_only_the_rest():
    class FailsOnSecond(FakeLangfuse):
        def create_prompt(self, **fields):
            if len(self.created) == 1 and not getattr(self, "recovered", False):
                raise ConnectionError("langfuse went away")
            super().create_prompt(**fields)

    client = FailsOnSecond()
    prompts = prompt_sync.local_prompts()
    reported = []
    try:
        prompt_sync.apply(client, prompt_sync.plan(client, prompts, Missing), "abc123", reported.append)
    except ConnectionError:
        pass
    else:
        raise AssertionError("중간 실패가 조용히 넘어가면 안 된다")
    assert [p.name for p in reported] == ["recommend-interpret"] and len(client.created) == 1  # 앞의 것은 남는다
    client.recovered = True
    again = prompt_sync.plan(client, prompts, Missing)
    assert [state for _, state in again] == ["same", "create", "create"]
    assert prompt_sync.apply(client, again, "abc123") == 2
    assert prompt_sync.mismatched(client, prompts, Missing) == []


def test_readback_detects_a_label_that_points_to_other_text_after_creation():
    class OtherWriter(FakeLangfuse):
        """우리가 만든 직후 다른 쓰기가 같은 라벨을 다른 본문으로 옮긴 상황."""

        def create_prompt(self, **fields):
            super().create_prompt(**fields)
            if fields["name"] == "recommend-generate":
                self.stored[(fields["name"], fields["labels"][0])] = "다른 사람이 올린 본문"

    client = OtherWriter()
    prompts = prompt_sync.local_prompts()
    assert prompt_sync.apply(client, prompt_sync.plan(client, prompts, Missing), "abc123") == 3
    assert [p.name for p in prompt_sync.mismatched(client, prompts, Missing)] == ["recommend-generate"]


def run_main(monkeypatch, client, argv, **keys):
    import langfuse
    from langfuse.api import NotFoundError

    from app.config import Settings

    client.missing = NotFoundError
    values = {"langfuse_public_key": "pk-synthetic", "langfuse_secret_key": "sk-synthetic", **keys}
    monkeypatch.setattr("app.config.get_settings", lambda: Settings(_env_file=None, **values))
    monkeypatch.setattr(langfuse, "Langfuse", lambda **fields: client)
    return prompt_sync.main(argv)


class RealMissing(FakeLangfuse):
    """SDK의 실제 '없음' 예외를 내는 가짜(main이 그 예외로 판단한다)."""

    def get_prompt(self, name, *, label, type, cache_ttl_seconds):
        if (name, label) not in self.stored:
            raise self.missing(body="not found")
        return SimpleNamespace(prompt=self.stored[(name, label)])


def test_main_compares_without_writing_and_apply_creates_then_reads_back(monkeypatch, capsys):
    client = RealMissing()
    assert run_main(monkeypatch, client, []) == 0 and client.created == []  # 인자 없이는 읽기만 한다
    assert run_main(monkeypatch, client, ["--apply", "--commit", "abc123"]) == 0 and len(client.created) == 3
    out = capsys.readouterr().out
    assert "created\trecommend-interpret\t" in out and "created_total\t3" in out


def test_main_fails_when_the_readback_differs_or_keys_are_missing(monkeypatch, capsys):
    class OtherWriter(RealMissing):
        def create_prompt(self, **fields):
            super().create_prompt(**fields)
            self.stored[(fields["name"], fields["labels"][0])] = "다른 사람이 올린 본문"

    assert run_main(monkeypatch, OtherWriter(), ["--apply"]) == 1
    assert "mismatch\trecommend-interpret" in capsys.readouterr().err
    assert run_main(monkeypatch, RealMissing(), ["--apply"], langfuse_secret_key="") == 2


def test_main_without_the_package_explains_and_fails(monkeypatch, capsys):
    monkeypatch.setitem(sys.modules, "langfuse", None)  # 패키지가 없는 환경
    assert prompt_sync.main([]) == 2
    assert "requirements-dev.txt" in capsys.readouterr().err


def test_list_mode_prints_hashes_without_network(capsys):
    assert prompt_sync.main(["--list"]) == 0
    lines = capsys.readouterr().out.strip().splitlines()
    assert len(lines) == 3 and lines[0].startswith(f"recommend-interpret\t{PROMPT_VERSION}\t")
