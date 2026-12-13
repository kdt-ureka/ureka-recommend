"""ragas 지표 계산. 검색 평가(`eval.search_eval`)가 남긴 결과를 ragas의 ID 기반 지표로 한 번 더 계산한다(이슈 #112).

검색도 모델도 부르지 않는다. 읽는 것은 검색 실행의 결과 파일과 정답표뿐이고, 계산은 작품 키의 집합 비교다.

- `IDBasedContextPrecision`: 돌려받은 상위 10편 중 정답표 작품의 비율. 분모는 **돌려받은 편수**다
- `IDBasedContextRecall`: 정답표 작품 중 상위 20편 안에 든 비율

같은 입력으로 검색 평가의 식(`P@10(정답표만)`, `Recall@20`)도 계산해 옆에 적는다. 재현율은 정의가 같아 값이 같아야 하고,
정밀도는 결과가 10편보다 적은 문항에서만 다르다(검색 평가의 분모는 항상 10). 그 밖의 차이는 요약의 `mismatch`에 남는다.

이 값은 정답표만 쓴 검산이다. 판단에 쓰는 지표는 판정을 채운 P@10(검색 평가)이며 이 도구는 그것을 대신하지 않는다.

ragas는 평가 전용 의존성이다(`requirements-ragas.txt`). 서버 이미지와 CI에는 없다. 설치돼 있지 않으면 안내하고 멈춘다.
ragas는 사용 통계를 기본으로 외부에 보내므로, 불러오기 전에 `RAGAS_DO_NOT_TRACK=true`를 넣는다.
"""

import argparse
import asyncio
import csv
import json
import math
import os
from collections.abc import Callable
from pathlib import Path

from eval.search_eval import CONTENT_KEY, RUN_NAME, data_folder, digest, inside, load_questions, snapshot

PRECISION_K = 10
RECALL_K = 20
TOLERANCE = 1e-9
TRACK_ENV = "RAGAS_DO_NOT_TRACK"
INSTALL_HINT = (
    "ragas가 설치돼 있지 않다. 평가 전용 의존성이다: "
    "python -m pip install --require-hashes -r requirements-dev.txt -r requirements-ragas.txt"
)

# (돌려받은 작품 키, 정답 작품 키) → (정밀도, 재현율). 시험에서는 ragas 없이 가짜로 바꾼다
Scorer = Callable[[list[tuple[list[str], list[str]]]], list[tuple[float, float]]]


def invalid(name: str, line: int | None, reason: str) -> SystemExit:
    where = f"{name} {line}행" if line else name
    return SystemExit(f"검색 실행의 결과 파일이 맞지 않는다: {where}: {reason}")


def load_results(raw: bytes, name: str) -> dict[str, list[str]]:
    """검색 실행의 `results.jsonl`에서 문항별 순위(작품 키)를 읽는다. 오류 문항은 빈 순위로 남아 있다."""
    try:
        lines = raw.decode("utf-8").splitlines()
    except UnicodeDecodeError:
        raise invalid(name, None, "UTF-8이 아니다") from None
    ranked: dict[str, list[str]] = {}
    for number, line in enumerate(lines, start=1):
        try:
            item = json.loads(line)
        except ValueError:
            raise invalid(name, number, "JSON이 아니다") from None
        if not isinstance(item, dict) or not isinstance(item.get("qid"), str) or not item["qid"]:
            raise invalid(name, number, "문항 번호가 없다")
        keys = item.get("relevance")
        if not isinstance(keys, list) or not all(isinstance(key, str) and CONTENT_KEY.fullmatch(key) for key in keys):
            raise invalid(name, number, "순위가 작품 키(movie:숫자, tv:숫자)의 목록이 아니다")
        if len(set(keys)) != len(keys):
            raise invalid(name, number, "순위에 같은 작품이 두 번 있다")
        if item["qid"] in ranked:
            raise invalid(name, number, "문항 번호가 겹친다")
        ranked[item["qid"]] = keys
    if not ranked:
        raise invalid(name, None, "문항이 없다")
    return ranked


def load_recorded(path: Path) -> dict[str, dict[str, float]]:
    """검색 실행의 `per_question.csv`에 적힌 정답표 기준 두 지표. 이 도구가 다시 계산한 값과 맞춰 보는 데 쓴다."""
    columns = ("P@10(정답표만)", "Recall@20")
    recorded: dict[str, dict[str, float]] = {}
    with open(path, encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        missing = [column for column in ("qid", *columns) if column not in (reader.fieldnames or [])]
        if missing:
            raise invalid(path.name, None, f"열이 없다: {missing}")
        for number, row in enumerate(reader, start=2):
            try:
                values = {column: float(row[column]) for column in columns}
            except (TypeError, ValueError):
                raise invalid(path.name, number, "지표가 숫자가 아니다") from None
            if not all(math.isfinite(value) for value in values.values()):
                raise invalid(path.name, number, "지표가 유한한 숫자가 아니다")
            recorded[row["qid"]] = values
    return recorded


def own(ranked: list[str], gold: set[str]) -> tuple[float, float]:
    """검색 평가와 같은 식의 (P@10(정답표만), Recall@20). 정밀도의 분모는 결과가 적어도 10이다."""
    hit = [key in gold for key in ranked]
    return sum(hit[:PRECISION_K]) / PRECISION_K, sum(hit[:RECALL_K]) / len(gold)


def ragas_scorer() -> tuple[Scorer, str]:
    """ragas의 ID 기반 두 지표로 채점하는 함수와 ragas 버전. 불러오기 전에 사용 통계 전송을 끈다."""
    os.environ[TRACK_ENV] = "true"  # 사용자가 다른 값을 넣어 두었어도 끈다. ragas는 불러올 때 이 값을 읽는다
    try:
        import ragas
        from ragas.dataset_schema import SingleTurnSample
        from ragas.metrics import IDBasedContextPrecision, IDBasedContextRecall
    except ImportError:
        raise SystemExit(INSTALL_HINT) from None
    precision, recall = IDBasedContextPrecision(), IDBasedContextRecall()

    async def one(retrieved: list[str], reference: list[str]) -> tuple[float, float]:
        return (
            await precision.single_turn_ascore(
                SingleTurnSample(retrieved_context_ids=retrieved[:PRECISION_K], reference_context_ids=reference)
            ),
            await recall.single_turn_ascore(
                SingleTurnSample(retrieved_context_ids=retrieved[:RECALL_K], reference_context_ids=reference)
            ),
        )

    async def every(pairs: list[tuple[list[str], list[str]]]) -> list[tuple[float, float]]:
        return [await one(retrieved, reference) for retrieved, reference in pairs]

    return (lambda pairs: asyncio.run(every(pairs))), ragas.__version__


def compare(
    questions: list[dict], ranked: dict[str, list[str]], recorded: dict[str, dict[str, float]], scorer: Scorer
) -> list[dict]:
    """문항별로 ragas 값과 검색 평가의 식으로 계산한 값을 나란히 적는다.

    결과가 없는 문항(검색 오류나 0편)은 ragas에 넣지 않는다. 돌려받은 것이 없으면 정밀도의 분모가 0이라 값이 없다.
    `차이`에는 정의로 설명되지 않는 어긋남만 적는다. 결과가 10편보다 적어 정밀도의 분모가 다른 것은 `분모 차이`에
    적는다.
    """
    scored = [q for q in questions if ranked[q["qid"]]]
    values = scorer([(ranked[q["qid"]], q["relevant_content_keys"].split("|")) for q in scored])
    if len(values) != len(scored):
        raise SystemExit("ragas가 돌려준 값의 수가 문항 수와 다르다")
    by_qid = dict(zip((q["qid"] for q in scored), values, strict=True))
    rows = []
    for q in questions:
        qid, keys = q["qid"], ranked[q["qid"]]
        gold = set(q["relevant_content_keys"].split("|"))
        precision, recall = own(keys, gold)
        ragas_precision, ragas_recall = by_qid.get(qid, (None, None))
        short = bool(keys) and len(keys) < PRECISION_K
        problems = []
        if qid in by_qid:
            for name, value in (("정밀도가", ragas_precision), ("재현율이", ragas_recall)):
                if not isinstance(value, float) or not math.isfinite(value) or not 0 <= value <= 1:
                    problems.append(f"ragas {name} 0~1의 숫자가 아니다")
            if not problems:
                # 정의가 같은 것끼리만 맞춰 본다: 재현율은 그대로, 정밀도는 분모를 돌려받은 편수로 맞춘 값
                if abs(ragas_recall - recall) > TOLERANCE:
                    problems.append("재현율이 다르다")
                if abs(ragas_precision * min(len(keys), PRECISION_K) - precision * PRECISION_K) > TOLERANCE:
                    problems.append("정밀도의 맞은 편수가 다르다")
        if qid in recorded:
            was = recorded[qid]
            if abs(was["P@10(정답표만)"] - precision) > TOLERANCE or abs(was["Recall@20"] - recall) > TOLERANCE:
                problems.append("검색 실행이 적어 둔 값과 다시 계산한 값이 다르다")
        else:
            problems.append("검색 실행의 문항별 표에 없다")
        rows.append(
            {
                "qid": qid,
                "유형": q.get("question_type", ""),
                "결과 수": len(keys),
                "정답 수": len(gold),
                "ragas 정밀도@10": ragas_precision,
                "P@10(정답표만)": precision,
                "ragas 재현율@20": ragas_recall,
                "Recall@20": recall,
                "분모 차이": "결과가 10편 미만" if short else "",
                "차이": "; ".join(problems),
            }
        )
    return rows


def mean(values: list[float | None]) -> float | None:
    present = [value for value in values if value is not None]
    return round(sum(present) / len(present), 4) if present else None


def main(argv: list[str] | None = None, scorer: Scorer | None = None) -> int:
    parser = argparse.ArgumentParser(description="검색 평가 결과를 ragas의 ID 기반 지표로 계산(모델 호출 없음)")
    parser.add_argument("--data", required=True, help="정답표와 검색 실행 결과가 있는 저장소 밖 폴더")
    parser.add_argument("--search-run", required=True, help="읽을 검색 실행 이름(<data>/out/<이름>)")
    parser.add_argument("--run", required=True, help="실행 이름. 결과는 <data>/out/<run>에 남는다")
    a = parser.parse_args(argv)
    for name in (a.run, a.search_run):
        if not RUN_NAME.fullmatch(name):
            raise SystemExit("실행 이름은 글자·숫자로 시작하고 글자·숫자·점·밑줄·붙임표만 쓴다(경로는 받지 않는다)")
    data = data_folder(Path(a.data))
    out = inside(data, data / "out" / a.run)
    if out.exists():
        raise SystemExit(f"이미 있는 실행 이름: {out}")
    source = inside(data, data / "out" / a.search_run)
    files = {name: inside(data, source / name) for name in ("results.jsonl", "per_question.csv", "summary.json")}
    missing = [name for name, path in files.items() if not path.is_file()]
    if missing:
        raise SystemExit(f"검색 실행의 결과 파일이 없다: {a.search_run}: {missing}")

    hashes: dict[str, str] = {}
    raw, hashes["questions"] = snapshot(inside(data, data / "questions.csv"))
    questions = load_questions(data / "questions.csv", raw)
    try:
        searched = json.loads(files["summary.json"].read_text(encoding="utf-8"))["inputs"]["questions"]
    except (ValueError, KeyError, TypeError):
        raise invalid("summary.json", None, "문항 파일의 해시가 없다") from None
    if searched != hashes["questions"]:  # 정답이 바뀌었으면 그때의 순위와 지금의 정답을 섞어 채점하게 된다
        raise SystemExit("검색 실행 때의 문항 파일과 지금 문항 파일이 다르다(해시 불일치)")
    raw, hashes["results"] = snapshot(files["results.jsonl"])
    ranked = load_results(raw, "results.jsonl")
    unknown = sorted(set(ranked) - {q["qid"] for q in questions})
    if unknown:
        raise SystemExit(f"문항 파일에 없는 문항이 검색 결과에 있다: {unknown}")
    questions = [q for q in questions if q["qid"] in ranked]  # 검색 실행이 일부 문항만 돌았으면 그 문항만
    hashes["perQuestion"] = digest(files["per_question.csv"])
    recorded = load_recorded(files["per_question.csv"])

    version = "(시험용 채점기)"
    if scorer is None:
        scorer, version = ragas_scorer()
    rows = compare(questions, ranked, recorded, scorer)

    out.mkdir(parents=True)
    inside(data, out)
    with open(out / "per_question.csv", "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    types = list(dict.fromkeys(row["유형"] for row in rows))

    def averages(part: list[dict]) -> dict:
        columns = ("ragas 정밀도@10", "P@10(정답표만)", "ragas 재현율@20", "Recall@20")
        return {"문항": len(part)} | {column: mean([row[column] for row in part]) for column in columns}

    summary = {
        "run": a.run,
        "searchRun": a.search_run,
        "ragas": version,
        "metrics": {
            "precision": f"IDBasedContextPrecision@{PRECISION_K}",
            "recall": f"IDBasedContextRecall@{RECALL_K}",
        },
        "note": "정답표만 쓴 검산이다. 판단 지표(판정을 채운 P@10)가 아니다. ragas 평균은 결과가 없는 문항을 뺀 값이다",
        "inputs": hashes,
        "script": digest(Path(__file__)),
        "noResult": [row["qid"] for row in rows if not row["결과 수"]],
        "denominatorDiffers": [row["qid"] for row in rows if row["분모 차이"]],
        "mismatch": {row["qid"]: row["차이"] for row in rows if row["차이"]},
        "전체": averages(rows),
        "유형별": {name: averages([row for row in rows if row["유형"] == name]) for name in types},
    }
    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    # 수치는 화면에 찍지 않는다(로그로 복사될 수 있다). 파일에만 남긴다
    counts = {"문항": len(rows), "결과 없음": len(summary["noResult"])}
    counts |= {"분모가 다른 문항": len(summary["denominatorDiffers"]), "어긋난 문항": len(summary["mismatch"])}
    print(json.dumps({"run": a.run, **counts}, ensure_ascii=False))
    print(f"결과: {out}")
    return 1 if summary["mismatch"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
