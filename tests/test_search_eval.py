"""검색 평가 코드(eval/search_eval.py)의 조건 변환·지표 계산. DB와 실제 평가 데이터 없이 가짜 값으로만 본다."""

import json
from pathlib import Path

import pytest

if not (Path(__file__).resolve().parents[1] / "eval" / "search_eval.py").is_file():
    # Docker 이미지의 테스트 단계는 app과 tests만 복사한다. eval은 이미지에 넣지 않으므로 거기서는 건너뛴다.
    pytest.skip("eval 폴더가 없는 환경", allow_module_level=True)

from eval import search_eval  # noqa: E402

PROVIDERS = {"netflix": "00000000-0000-7000-8000-000000000011", "watcha": "00000000-0000-7000-8000-000000000016"}


def question(qid: str, hard: dict, gold: list[str], text: str = "") -> dict:
    return {
        "qid": qid,
        "question": text or qid,
        "question_type": "유형",
        "structured_query": json.dumps({"hard_filters": hard}, ensure_ascii=False),
        "relevant_content_keys": "|".join(gold),
    }


def test_convert_moves_every_supported_condition():
    hard = {
        "media_type": "movie",
        "genres_any": ["스릴러", "Adventure"],
        "content_group": "documentary",
        "runtime_max": 120,
        "release_year_min": "2010",
        "origin_country_any": ["KR"],
        "original_language": "ko",
        "certification_any": ["전체관람가", "15세"],
        "cast_names_any": ["가상 배우"],
        "on_netflix": True,
        "on_watcha": None,
    }
    filters, otts, lost = search_eval.convert(hard, PROVIDERS)
    assert filters == {
        "media": "movie",
        "genres_any": sorted({53, 12, 10759, 99}),
        "runtime_max": 120,
        "release_year_min": 2010,
        "countries": ["KR"],
        "languages": ["ko"],
        "rating_max": "15",
        "people": ["가상 배우"],
    }
    assert otts == [PROVIDERS["netflix"]]
    assert lost == []
    search_eval.build_spec(filters, otts, 20)  # 서비스 어댑터의 입력 검사를 통과한다


def test_convert_reports_what_it_could_not_move():
    hard = {"genres_any": ["스포츠", "드라마"], "certification_any": ["미정"], "on_tving": True}
    filters, otts, lost = search_eval.convert(hard, PROVIDERS)
    assert filters == {"genres_any": [18, 10766]}
    assert otts == []
    assert lost == ["genre:스포츠", "certification:미정", "ott:tving"]


@pytest.mark.parametrize(
    ("tv_types", "media"),
    [([], "tv"), (["Reality"], "variety"), (["Scripted", "Miniseries"], "series"), (["Scripted", "Reality"], "tv")],
)
def test_convert_tv_kind(tv_types, media):
    assert search_eval.convert({"media_type": "tv", "tv_type_any": tv_types}, {})[0] == {"media": media}


def test_empty_conditions_make_no_filters():
    hard = {"media_type": None, "genres_any": [], "runtime_max": None, "on_netflix": None, "original_language": None}
    assert search_eval.convert(hard, PROVIDERS) == ({}, [], [])


def test_score_uses_gold_and_judgments_separately():
    ranked = ["movie:1", "movie:2", "movie:3", "movie:4"] + [f"movie:{n}" for n in range(10, 26)]
    gold = {"movie:2", "movie:20", "movie:999"}  # 2위, 15위, 결과에 없음
    judged = {"movie:1": 3, "movie:3": 1, "movie:4": 2}
    result = search_eval.score(ranked, gold, judged)
    assert result["P@10"] == 0.3  # 정답표 1편 + 판정 2점 이상 2편
    assert result["P@10(정답표만)"] == 0.1
    assert result["Hit@10"] == 1.0
    assert result["MRR@10"] == 0.5
    assert result["Recall@20"] == pytest.approx(2 / 3)
    assert result["판정 커버리지"] == 0.4  # 정답표 1 + 판정 기록 3
    assert 0 < result["nDCG@10"] < 1


def test_score_without_results_or_hits():
    empty = search_eval.score([], {"movie:1"}, {})
    assert (empty["P@10"], empty["Hit@10"], empty["MRR@10"], empty["Recall@20"], empty["판정 커버리지"]) == (
        0,
        0,
        0,
        0,
        None,
    )
    late = search_eval.score([f"movie:{n}" for n in range(1, 21)], {"movie:11"}, {})
    assert (late["Hit@10"], late["MRR@10"], late["Recall@20"]) == (0.0, 0.0, 1.0)  # 11위는 상위 10편 밖이다


def test_ndcg_rewards_earlier_hits():
    assert search_eval.ndcg([1, 0, 0]) == 1.0
    assert search_eval.ndcg([0, 0, 1]) < search_eval.ndcg([0, 1, 0]) < 1.0
    assert search_eval.ndcg([0, 0]) == 0.0


def test_evaluate_sends_unit_vector_and_valid_spec():
    calls = []

    def search(vector, spec):
        calls.append((vector, spec))
        return {
            "status": "OK",
            "relevance": [{"content_key": "movie:1"}, {"content_key": "movie:2"}],
            "famous": [{"content_key": "movie:3"}],
            "metadata": {"semantic_pool_size": 7},
        }

    questions = [question("q1", {"media_type": "movie", "genres_any": ["스포츠"]}, ["movie:2", "movie:9"], "문장")]
    rows, raw = search_eval.evaluate(
        questions, {"문장": [3.0, 4.0]}, {("q1", "movie:1"): 3, ("q2", "movie:2"): 0}, {}, {"movie:2"}, search, 20
    )
    vector, spec = calls[0]
    assert vector == [0.6, 0.8]
    assert spec["filters"] == {"media": "movie"} and spec["relevance_limit"] == 20
    assert spec["preference"]["genre_enabled"] is False and spec["excluded_content_ids"] == []
    row = rows[0]
    assert (row["P@10"], row["MRR@10"], row["Recall@20"], row["결과 수"], row["후보 풀"]) == (0.2, 0.5, 0.5, 2, 7)
    assert (row["DB에 없는 정답"], row["옮기지 못한 조건"], row["오류"]) == (1, "genre:스포츠", "")
    assert raw[0]["relevance"] == ["movie:1", "movie:2"] and raw[0]["famous"] == ["movie:3"]


def test_evaluate_keeps_failed_question_as_zero():
    def search(vector, spec):
        raise RuntimeError("가짜 실패")

    rows, _ = search_eval.evaluate([question("q1", {}, ["movie:1"])], {"q1": [1.0]}, {}, {}, set(), search, 20)
    assert rows[0]["오류"].startswith("RuntimeError") and rows[0]["status"] == "error"
    assert search_eval.summarize(rows)["Hit@10"] == 0.0  # 오류 문항을 평균에서 빼지 않는다


def test_evaluate_stops_when_a_vector_is_missing():
    with pytest.raises(SystemExit, match="q1"):
        search_eval.evaluate([question("q1", {}, ["movie:1"])], {}, {}, {}, set(), lambda v, s: {}, 20)


def test_unit_rejects_zero_vector():
    with pytest.raises(ValueError):
        search_eval.unit([0.0, 0.0])


def test_data_inside_repository_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="저장소 밖"):
        search_eval.outside_repo(search_eval.REPO / "eval" / "data")
    assert search_eval.outside_repo(tmp_path) == tmp_path.resolve()


def test_main_writes_results_outside_repository(tmp_path, monkeypatch):
    rows = [question("q1", {"media_type": "movie"}, ["movie:1"], "문장")]
    with open(tmp_path / "questions.csv", "w", encoding="utf-8", newline="") as handle:
        import csv

        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (tmp_path / "query_vectors.json").write_text(json.dumps({"문장": [1.0, 0.0]}), encoding="utf-8")

    class Fake:
        def __init__(self, *args):
            pass

        def rows(self, statement):
            if "ott_providers" in statement:
                return [["netflix", PROVIDERS["netflix"]]]
            return [["1"]] if "count" in statement else [["movie:1"]]

        def search(self, vector, spec):
            return {"status": "OK", "relevance": [{"content_key": "movie:1"}], "famous": [], "metadata": {}}

    monkeypatch.setattr(search_eval, "Database", Fake)
    assert search_eval.main(["--data", str(tmp_path), "--run", "r1"]) == 0
    summary = json.loads((tmp_path / "out" / "r1" / "summary.json").read_text(encoding="utf-8"))
    assert (
        summary["전체"]["Hit@10"] == 1.0
        and summary["errors"] == []
        and set(summary["inputs"]) == {"questions", "vectors"}
    )
    assert (tmp_path / "out" / "r1" / "per_question.csv").is_file()
    with pytest.raises(SystemExit, match="이미 있는"):
        search_eval.main(["--data", str(tmp_path), "--run", "r1"])
