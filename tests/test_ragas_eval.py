"""ragas 지표 계산 도구(eval/ragas_eval.py). 실제 평가 데이터 없이 가짜 검색 결과로만 본다.

ragas는 평가 전용 의존성이라 CI에는 없다. 입력 변환·비교·경로 검사는 가짜 채점기로 보고, ragas를 실제로 부르는 시험은
설치돼 있을 때만 돈다.
"""

import csv
import hashlib
import importlib
import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

if not (Path(__file__).resolve().parents[1] / "eval" / "ragas_eval.py").is_file():
    # Docker 이미지의 테스트 단계는 app과 tests만 복사한다. eval은 이미지에 넣지 않으므로 거기서는 건너뛴다.
    pytest.skip("eval 폴더가 없는 환경", allow_module_level=True)

# import 문으로 쓰지 않는다(tests/test_search_eval.py와 같은 이유: 로컬과 Docker의 린트 결과가 달라진다).
ragas_eval = importlib.import_module("eval.ragas_eval")

HEADER = ["qid", "question", "question_type", "structured_query", "relevant_content_keys"]
needs_ragas = pytest.mark.skipif(importlib.util.find_spec("ragas") is None, reason="ragas가 설치돼 있지 않다")


def exact(pairs):
    """ragas의 정의대로 계산하는 가짜 채점기: 정밀도의 분모는 돌려받은 편수(상위 10편), 재현율은 상위 20편."""
    values = []
    for retrieved, reference in pairs:
        top = retrieved[:10]
        values.append(
            (
                sum(key in reference for key in top) / len(top),
                sum(key in retrieved[:20] for key in reference) / len(reference),
            )
        )
    return values


def keys(*numbers: int) -> list[str]:
    return [f"movie:{number}" for number in numbers]


def write(folder: Path, questions: dict[str, list[str]], ranked: dict[str, list[str]], recorded=None) -> Path:
    """문항 파일과 검색 실행 `s1`의 결과 세 파일을 만든다. `recorded`를 주지 않으면 검색 평가의 식으로 채운다."""
    with open(folder / "questions.csv", "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(HEADER)
        for qid, gold in questions.items():
            writer.writerow([qid, f"문장 {qid}", "유형", '{"hard_filters": {}}', "|".join(gold)])
    source = folder / "out" / "s1"
    source.mkdir(parents=True)
    with open(source / "results.jsonl", "w", encoding="utf-8") as handle:
        handle.writelines(json.dumps({"qid": qid, "relevance": found}) + "\n" for qid, found in ranked.items())
    with open(source / "per_question.csv", "w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["qid", "P@10(정답표만)", "Recall@20"])
        for qid, found in ranked.items():
            precision, recall = ragas_eval.own(found, set(questions[qid]))
            writer.writerow([qid, *(recorded or {}).get(qid, (precision, recall))])
    digest = hashlib.sha256((folder / "questions.csv").read_bytes()).hexdigest()
    (source / "summary.json").write_text(json.dumps({"inputs": {"questions": digest}}), encoding="utf-8")
    return source


def run(folder: Path, scorer=exact, name: str = "r1") -> tuple[int, dict, list[dict]]:
    code = ragas_eval.main(["--data", str(folder), "--search-run", "s1", "--run", name], scorer)
    out = folder / "out" / name
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    with open(out / "per_question.csv", encoding="utf-8-sig", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return code, summary, rows


def test_full_results_match_and_nothing_is_printed_but_counts(tmp_path, capsys):
    """결과가 10편 이상이면 ragas 값과 검색 평가의 값이 같다. 화면에는 건수와 위치만 찍는다."""
    write(tmp_path, {"q1": keys(1, 4, 50)}, {"q1": keys(*range(1, 21))})
    code, summary, rows = run(tmp_path)
    assert code == 0 and summary["mismatch"] == {} and summary["denominatorDiffers"] == []
    assert float(rows[0]["ragas 정밀도@10"]) == float(rows[0]["P@10(정답표만)"]) == 0.2
    assert float(rows[0]["ragas 재현율@20"]) == float(rows[0]["Recall@20"]) == pytest.approx(2 / 3)
    assert summary["searchRun"] == "s1" and set(summary["inputs"]) == {"questions", "results", "perQuestion"}
    printed = capsys.readouterr().out
    assert '"문항": 1' in printed and '"어긋난 문항": 0' in printed
    for hidden in ("0.2", "0.66", "movie:", "정밀도", "재현율"):
        assert hidden not in printed


def test_fewer_than_ten_results_is_a_denominator_difference_not_a_mismatch(tmp_path):
    """결과가 4편이면 ragas 정밀도의 분모는 4, 검색 평가는 10이다. 정의의 차이라 어긋남으로 세지 않는다."""
    write(tmp_path, {"q1": keys(1, 4, 5, 6)}, {"q1": keys(1, 2, 3, 4)})
    code, summary, rows = run(tmp_path)
    assert code == 0 and summary["mismatch"] == {} and summary["denominatorDiffers"] == ["q1"]
    assert float(rows[0]["ragas 정밀도@10"]) == 0.5 and float(rows[0]["P@10(정답표만)"]) == 0.2
    assert float(rows[0]["ragas 재현율@20"]) == float(rows[0]["Recall@20"]) == 0.5


def test_question_without_results_is_not_sent_to_the_scorer(tmp_path):
    """검색 오류나 0편인 문항은 ragas에 넣지 않는다(정밀도의 분모가 0이다). 값은 비워 두고 평균에서 뺀다."""
    sent = []

    def scorer(pairs):
        sent.extend(pairs)
        return exact(pairs)

    write(tmp_path, {"q1": keys(1), "q2": keys(2)}, {"q1": [], "q2": keys(*range(1, 11))})
    code, summary, rows = run(tmp_path, scorer)
    assert code == 0 and summary["noResult"] == ["q1"] and len(sent) == 1
    assert rows[0]["ragas 정밀도@10"] == "" and float(rows[0]["P@10(정답표만)"]) == 0.0
    assert summary["전체"]["ragas 정밀도@10"] == 0.1 and summary["전체"]["P@10(정답표만)"] == 0.05


@pytest.mark.parametrize(
    ("scorer", "reason"),
    [
        (lambda pairs: [(0.3, 1.0) for _ in pairs], "정밀도의 맞은 편수가 다르다"),
        (lambda pairs: [(0.2, 0.5) for _ in pairs], "재현율이 다르다"),
        (lambda pairs: [(float("nan"), 1.0) for _ in pairs], "ragas 정밀도가 0~1의 숫자가 아니다"),
        (lambda pairs: [(0.2, 1.5) for _ in pairs], "ragas 재현율이 0~1의 숫자가 아니다"),
    ],
)
def test_a_value_that_differs_from_ours_is_reported_and_fails(tmp_path, scorer, reason):
    """대조군과 짝: 같은 입력에서 채점기 값만 틀리게 하면 그 문항이 요약에 남고 종료 코드가 1이다."""
    write(tmp_path, {"q1": keys(1, 4)}, {"q1": keys(*range(1, 11))})
    code, summary, _ = run(tmp_path, scorer)
    assert code == 1 and reason in summary["mismatch"]["q1"]


def test_recorded_value_that_differs_from_the_recomputed_one_is_reported(tmp_path):
    """검색 실행이 적어 둔 값이 지금 다시 계산한 값과 다르면(결과 파일이 손상됐거나 식이 바뀜) 어긋남이다."""
    write(tmp_path, {"q1": keys(1, 4)}, {"q1": keys(*range(1, 11))}, recorded={"q1": (0.3, 1.0)})
    code, summary, _ = run(tmp_path)
    assert code == 1 and "적어 둔 값" in summary["mismatch"]["q1"]


def test_only_questions_that_the_search_run_covered_are_scored(tmp_path):
    write(tmp_path, {"q1": keys(1), "q2": keys(2)}, {"q2": keys(*range(1, 11))})
    _, summary, rows = run(tmp_path)
    assert [row["qid"] for row in rows] == ["q2"] and summary["전체"]["문항"] == 1


def test_changed_question_file_is_refused(tmp_path):
    """검색 뒤 정답표가 바뀌었으면 그때의 순위와 지금의 정답을 섞지 않고 멈춘다."""
    write(tmp_path, {"q1": keys(1)}, {"q1": keys(1, 2)})
    with open(tmp_path / "questions.csv", "a", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerow(["q9", "문장", "유형", '{"hard_filters": {}}', "movie:9"])
    with pytest.raises(SystemExit, match="해시 불일치"):
        ragas_eval.main(["--data", str(tmp_path), "--search-run", "s1", "--run", "r1"], exact)
    assert not (tmp_path / "out" / "r1").exists()


@pytest.mark.parametrize(
    ("line", "reason"),
    [
        ("not json", "JSON이 아니다"),
        ('{"relevance": []}', "문항 번호가 없다"),
        ('{"qid": "q1", "relevance": "movie:1"}', "목록이 아니다"),
        ('{"qid": "q1", "relevance": ["영화"]}', "목록이 아니다"),
        ('{"qid": "q1", "relevance": ["movie:1", "movie:1"]}', "두 번"),
    ],
)
def test_broken_result_lines_are_refused(line, reason):
    with pytest.raises(SystemExit, match=reason):
        ragas_eval.load_results(line.encode(), "results.jsonl")


def test_duplicate_and_empty_result_files_are_refused():
    twice = b'{"qid": "q1", "relevance": []}\n{"qid": "q1", "relevance": []}\n'
    with pytest.raises(SystemExit, match="겹친다"):
        ragas_eval.load_results(twice, "results.jsonl")
    with pytest.raises(SystemExit, match="문항이 없다"):
        ragas_eval.load_results(b"", "results.jsonl")


def test_result_for_an_unknown_question_is_refused(tmp_path):
    source = write(tmp_path, {"q1": keys(1)}, {"q1": keys(1)})
    with open(source / "results.jsonl", "a", encoding="utf-8") as handle:
        handle.write(json.dumps({"qid": "q9", "relevance": []}) + "\n")
    with pytest.raises(SystemExit, match="문항 파일에 없는 문항"):
        ragas_eval.main(["--data", str(tmp_path), "--search-run", "s1", "--run", "r1"], exact)


def test_missing_search_run_and_existing_run_and_path_names_are_refused(tmp_path):
    write(tmp_path, {"q1": keys(1)}, {"q1": keys(1)})
    with pytest.raises(SystemExit, match="결과 파일이 없다"):
        ragas_eval.main(["--data", str(tmp_path), "--search-run", "none", "--run", "r1"], exact)
    with pytest.raises(SystemExit, match="이미 있는"):
        ragas_eval.main(["--data", str(tmp_path), "--search-run", "s1", "--run", "s1"], exact)
    for bad in (["--search-run", "../s1", "--run", "r1"], ["--search-run", "s1", "--run", "a/b"]):
        with pytest.raises(SystemExit, match="실행 이름"):
            ragas_eval.main(["--data", str(tmp_path), *bad], exact)


def test_data_folder_inside_a_git_repository_is_refused(tmp_path):
    (tmp_path / ".git").mkdir()
    folder = tmp_path / "data"
    folder.mkdir()
    write(folder, {"q1": keys(1)}, {"q1": keys(1)})
    with pytest.raises(SystemExit, match="git 저장소 밖"):
        ragas_eval.main(["--data", str(folder), "--search-run", "s1", "--run", "r1"], exact)


def test_search_run_that_links_outside_the_data_folder_is_refused(tmp_path):
    data, elsewhere = tmp_path / "data", tmp_path / "elsewhere"
    data.mkdir()
    elsewhere.mkdir()
    source = write(elsewhere, {"q1": keys(1)}, {"q1": keys(1)})
    (data / "questions.csv").write_bytes((elsewhere / "questions.csv").read_bytes())
    (data / "out").mkdir()
    (data / "out" / "s1").symlink_to(source, target_is_directory=True)
    with pytest.raises(SystemExit, match="데이터 폴더 밖"):
        ragas_eval.main(["--data", str(data), "--search-run", "s1", "--run", "r1"], exact)


def test_missing_ragas_is_explained_and_tracking_is_turned_off(monkeypatch):
    """ragas가 없으면 설치 방법을 안내하고 멈춘다. 불러오기를 시도하기 전에 사용 통계 전송을 끈다."""
    monkeypatch.setenv(ragas_eval.TRACK_ENV, "false")
    monkeypatch.setitem(sys.modules, "ragas", None)  # None을 넣어 두면 import가 ImportError를 낸다
    with pytest.raises(SystemExit, match="requirements-ragas.txt"):
        ragas_eval.ragas_scorer()
    assert os.environ[ragas_eval.TRACK_ENV] == "true"


@needs_ragas
def test_real_ragas_agrees_with_the_fake_scorer_and_our_formulas():
    """실제 ragas의 두 지표가 이 도구가 전제한 정의(분모는 돌려받은 편수, 상위 10·20편)와 같은지 본다."""
    scorer, version = ragas_eval.ragas_scorer()
    pairs = [
        (keys(*range(1, 21)), keys(1, 4, 50)),  # 10편 이상
        (keys(1, 2, 3, 4), keys(1, 4, 5, 6)),  # 10편 미만
        (keys(*range(1, 31)), keys(15, 25)),  # 11~20위와 20위 밖의 정답
        (keys(7, 8), keys(1)),  # 맞은 것이 없음
    ]
    flat = [value for pair in scorer(pairs) for value in pair]
    assert version and flat == pytest.approx([value for pair in exact(pairs) for value in pair])


@needs_ragas
def test_real_ragas_run_from_the_command_line(tmp_path):
    """명령으로 실행했을 때 결과가 남고, 화면에는 건수만 나온다."""
    write(tmp_path, {"q1": keys(1, 4, 50), "q2": keys(9)}, {"q1": keys(*range(1, 21)), "q2": keys(1, 2)})
    done = subprocess.run(
        [sys.executable, "-m", "eval.ragas_eval", "--data", str(tmp_path), "--search-run", "s1", "--run", "r1"],
        cwd=Path(__file__).resolve().parents[1],
        capture_output=True,
        text=True,
        check=False,
    )
    assert done.returncode == 0, done.stderr[-500:]
    summary = json.loads((tmp_path / "out" / "r1" / "summary.json").read_text(encoding="utf-8"))
    assert summary["mismatch"] == {} and summary["denominatorDiffers"] == ["q2"] and "시험용" not in summary["ragas"]
    assert "movie:" not in done.stdout
