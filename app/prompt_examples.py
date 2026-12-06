"""후속 요청 프롬프트에 붙일 예시를 원본(yaml)에서 읽고, 요청 상황에 맞는 것만 고른다.

프롬프트 파일(`app/prompts/<버전>.txt`)에는 규칙만 있고 예시는 원본(`<버전>.examples.yaml`)에만 있다.
예시마다 붙이는 상황(`when`)과 둔 이유(`purpose`), 종류(`kind`)를 적는다. 고르는 기준은 요청에 무엇이 들어
있는지뿐이고 사용자 문장은 보지 않는다. 그래서 같은 상황의 요청에는 언제나 같은 예시가 붙는다.
"""

import json
from collections.abc import Collection
from pathlib import Path

import yaml

PROMPTS = Path(__file__).parent / "prompts"
KINDS = ("convention", "common", "safety")
ALWAYS = "always"
# 요청 상황의 이름: notice = <직전 안내>가 있다, selected = 화면에서 고른 장르가 입력에 있다
SITUATIONS = ("notice", "selected")


def load(version: str) -> list[dict]:
    return yaml.safe_load((PROMPTS / f"{version}.examples.yaml").read_text(encoding="utf-8")) or []


def pick(examples: list[dict], situations: Collection[str]) -> list[dict]:
    """이 상황에 붙일 예시. 원본의 순서를 지킨다."""
    return [item for item in examples if item["when"] == ALWAYS or item["when"] in situations]


def _json(value: object) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def render(examples: list[dict]) -> str:
    """예시 목록을 프롬프트에 적히는 글로. 번호는 순서대로 매긴다. 예시가 없으면 빈 글이다."""
    if not examples:
        return ""
    blocks = []
    for number, item in enumerate(examples, 1):
        lines = [
            f"예시 {number}",
            f"<사용자 요청>{item['request']}</사용자 요청>",
            f"<이전 조건>{_json(item['previous'])}</이전 조건>",
        ]
        if item.get("selected"):
            lines.append(f"<이전 선택 조건>{item['selected']}</이전 선택 조건>")
        lines += [f"<직전 안내>{item['notice']}</직전 안내>", _json(item["output"])]
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks) + "\n"
