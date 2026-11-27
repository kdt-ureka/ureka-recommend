"""저장소의 프롬프트 파일을 Langfuse 프롬프트 관리에 올린다(이슈 #61).

정본은 저장소 파일(`app/prompts/*.txt`)이다. 서비스는 Langfuse에서 프롬프트를 받아 쓰지 않는다.
이 스크립트는 같은 내용을 Langfuse에 올려, 버전별 본문과 실험 결과를 한곳에서 볼 수 있게 할 뿐이다.

사용법(저장소 루트에서):
    python -m app.prompt_sync --list     # 로컬 프롬프트와 해시만 출력(네트워크 없음)
    python -m app.prompt_sync            # Langfuse와 비교만 한다(읽기 전용)
    python -m app.prompt_sync --apply    # 없는 버전을 Langfuse에 만든다

langfuse는 개발용 의존성이다(`requirements-dev.txt`). 서버 이미지에는 없으므로 로컬 개발 환경에서 돌린다.
키는 환경 변수 LANGFUSE_PUBLIC_KEY·LANGFUSE_SECRET_KEY·LANGFUSE_BASE_URL(또는 `.env`)에서 읽는다.
버전 이름(예: interp-v3.2.1)을 Langfuse 라벨로 쓴다.

보장하는 것과 아닌 것:
- 비교한 시점에 같은 버전 이름의 본문이 Langfuse와 다르면, 이 실행은 아무것도 만들지 않고 실패로 끝난다
  (버전 이름을 올리지 않고 본문을 고친 것이므로 사람이 확인해야 한다).
- 비교와 생성은 따로 일어난다. Langfuse 라벨은 버전 하나를 가리키는 옮길 수 있는 표시라서, 두 실행이 동시에
  돌거나 그 사이에 누가 화면에서 등록하면 같은 라벨의 버전이 둘 생기고 라벨이 나중 것으로 옮겨 갈 수 있다.
  **이 도구는 그 경우를 막지 못하고, 두 실행 모두 성공으로 끝날 수 있다**(끝의 다시 읽기도 그 순간의 값만 본다).
- 그래서 쓰기는 한 경로로만 한다(운영 절차, 2026-11-26 결정). `--apply`는 recommend 담당자 한 사람이, main에
  병합된 커밋에서만 돌린다. Langfuse 화면에서 이 이름들(recommend-*)의 프롬프트를 손으로 만들거나 라벨을 옮기지
  않는다. 이 절차는 사람이 지키는 규칙이지 도구가 강제하는 것이 아니다.
- 절차를 벗어나 라벨이 바뀌면, 다음에 누구든 인자 없이 비교를 돌릴 때 conflict(종료 코드 1)로 드러난다. 서비스는
  저장소 파일을 읽으므로 그동안에도 서비스 동작은 바뀌지 않는다. 틀어지는 것은 Langfuse 화면의 본문뿐이다.
- 쓰는 사람이 늘거나 자동화하게 되면 쓰기 경로를 하나(예: main 병합 때의 CI)로 옮긴다.
- 여러 프롬프트를 만드는 중에 실패하면 앞서 만든 것은 Langfuse에 남는다(되돌리지 않는다). 만든 것은 만들 때마다
  한 줄씩 출력하고, 다시 돌리면 남은 것만 만든다.
- `--apply`는 끝에 Langfuse에서 다시 읽어 라벨이 가리키는 본문이 로컬과 같은지 확인한다. 다르면 실패로 끝난다
  (그 사이에 다른 쓰기가 끼어든 것이다).
"""

import argparse
import hashlib
import sys
from dataclasses import dataclass
from pathlib import Path

PROMPTS = Path(__file__).parent / "prompts"


@dataclass(frozen=True)
class LocalPrompt:
    name: str  # Langfuse 프롬프트 이름
    version: str  # 저장소의 버전 이름이자 Langfuse 라벨
    text: str

    @property
    def sha256(self) -> str:
        return hashlib.sha256(self.text.encode("utf-8")).hexdigest()


def local_prompts() -> list[LocalPrompt]:
    """서비스가 실제로 쓰는 버전 상수에서 읽는다. 파일을 고치면 이 목록도 같이 바뀐다."""
    from app.generate import BACKFILL_VERSION, GEN_VERSION
    from app.interpret import PROMPT_VERSION

    return [
        LocalPrompt(f"recommend-{stage}", version, (PROMPTS / f"{version}.txt").read_text(encoding="utf-8"))
        for stage, version in (
            ("interpret", PROMPT_VERSION),
            ("generate", GEN_VERSION),
            ("backfill", BACKFILL_VERSION),
        )
    ]


def plan(client, prompts: list[LocalPrompt], not_found: type[Exception]) -> list[tuple[LocalPrompt, str]]:
    """프롬프트마다 상태를 정한다: same(이미 같음)·create(없음)·conflict(같은 버전 이름, 다른 본문)."""
    result = []
    for prompt in prompts:
        try:
            remote = client.get_prompt(prompt.name, label=prompt.version, type="text", cache_ttl_seconds=0)
        except not_found:
            result.append((prompt, "create"))
            continue
        result.append((prompt, "same" if remote.prompt == prompt.text else "conflict"))
    return result


def apply(client, planned: list[tuple[LocalPrompt, str]], commit: str, report=lambda prompt: None) -> int:
    """비교 결과에 충돌이 하나라도 있으면 아무것도 만들지 않는다. 만든 개수를 돌려준다.

    하나씩 만들며 만들 때마다 report를 부른다. 중간에 실패하면 예외가 그대로 나가고 앞서 만든 것은 남는다.
    """
    if any(state == "conflict" for _, state in planned):
        return 0
    created = 0
    for prompt, state in planned:
        if state != "create":
            continue
        client.create_prompt(
            name=prompt.name,
            prompt=prompt.text,
            labels=[prompt.version],
            type="text",
            config={"version": prompt.version, "sha256": prompt.sha256, "source": f"app/prompts/{prompt.version}.txt"},
            commit_message=commit,
        )
        created += 1
        report(prompt)
    return created


def mismatched(client, prompts: list[LocalPrompt], not_found: type[Exception]) -> list[LocalPrompt]:
    """다시 읽었을 때 라벨이 가리키는 본문이 로컬과 같지 않은(또는 없는) 프롬프트."""
    return [prompt for prompt, state in plan(client, prompts, not_found) if state != "same"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list", action="store_true", help="로컬 프롬프트와 해시만 출력한다(네트워크 없음)")
    parser.add_argument("--apply", action="store_true", help="없는 버전을 Langfuse에 만든다")
    parser.add_argument("--commit", default="", help="Langfuse 커밋 메시지에 남길 git 커밋")
    args = parser.parse_args(argv)
    prompts = local_prompts()
    if args.list:
        for prompt in prompts:
            print(f"{prompt.name}\t{prompt.version}\t{prompt.sha256[:16]}\t{len(prompt.text)}자")
        return 0

    try:
        from langfuse import Langfuse
        from langfuse.api import NotFoundError
    except ImportError:
        print("langfuse 패키지가 없습니다. requirements-dev.txt로 설치한 환경에서 실행하세요.", file=sys.stderr)
        return 2

    from app.config import get_settings

    settings = get_settings()
    public, secret = settings.langfuse_public_key.get_secret_value(), settings.langfuse_secret_key.get_secret_value()
    if not public or not secret:
        print("LANGFUSE_PUBLIC_KEY와 LANGFUSE_SECRET_KEY가 필요합니다.", file=sys.stderr)
        return 2
    client = Langfuse(public_key=public, secret_key=secret, base_url=settings.langfuse_base_url, tracing_enabled=False)
    planned = plan(client, prompts, NotFoundError)
    for prompt, state in planned:
        print(f"{state}\t{prompt.name}\t{prompt.version}\t{prompt.sha256[:16]}")
    if any(state == "conflict" for _, state in planned):
        print("같은 버전 이름의 본문이 Langfuse와 다릅니다. 아무것도 바꾸지 않았습니다.", file=sys.stderr)
        return 1
    if args.apply:
        count = apply(client, planned, args.commit, lambda prompt: print(f"created\t{prompt.name}\t{prompt.version}"))
        print(f"created_total\t{count}")
        wrong = mismatched(client, prompts, NotFoundError)
        for prompt in wrong:
            print(f"mismatch\t{prompt.name}\t{prompt.version}", file=sys.stderr)
        if wrong:
            print("만든 뒤 다시 읽은 본문이 로컬과 다릅니다. 다른 쓰기가 끼어들었는지 확인하세요.", file=sys.stderr)
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
