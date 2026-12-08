"""검색 평가 코드(eval/search_eval.py)의 조건 변환·지표 계산. DB와 실제 평가 데이터 없이 가짜 값으로만 본다."""

import csv
import importlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.errors import SearchError
from tests.test_search_v2 import make_result

if not (Path(__file__).resolve().parents[1] / "eval" / "search_eval.py").is_file():
    # Docker 이미지의 테스트 단계는 app과 tests만 복사한다. eval은 이미지에 넣지 않으므로 거기서는 건너뛴다.
    pytest.skip("eval 폴더가 없는 환경", allow_module_level=True)

# import 문으로 쓰지 않는다. eval 폴더가 없는 환경(Docker)에서는 ruff가 이 이름을 외부 패키지로 보고
# import 순서를 다르게 요구한다(로컬과 Docker의 린트 결과가 달라진다).
search_eval = importlib.import_module("eval.search_eval")

PROVIDERS = {"netflix": "00000000-0000-7000-8000-000000000011", "watcha": "00000000-0000-7000-8000-000000000016"}


def plain(raw, spec):
    """계약 검사 없이 키만 꺼내는 판독기(채점·흐름 시험용). 실제 판독기는 따로 시험한다."""
    make = SimpleNamespace
    return make(
        relevance=[make(content_key=row["content_key"], vote_count=row.get("vote_count")) for row in raw["relevance"]],
        famous=[make(content_key=row["content_key"]) for row in raw["famous"]],
        search_record={"semantic_pool_size": raw["metadata"].get("semantic_pool_size")},
    )


def recorder(calls: list):
    """부른 횟수를 남기고 정상 계약 응답을 돌려주는 가짜 검색. "검색을 부르지 않았다"를 확인할 때 쓴다."""

    def search(vector, spec):
        calls.append(spec)
        return make_result(spec, relevance=2, famous=0, preference=0.0)

    return search


def test_recorder_is_called_for_a_valid_question():
    """대조군: 정상 문항에서는 가짜 검색이 실제로 불리고 채점된다(안 불린 것이 가짜의 결함이 아님을 보인다)."""
    calls = []
    rows, _ = search_eval.evaluate([question("q1", {}, ["movie:1"])], {"q1": [1.0]}, {}, {}, set(), recorder(calls), 20)
    assert len(calls) == 1 and rows[0]["status"] == "OK"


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
        "certification_any": ["전체관람가", "12", "15세"],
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


def test_convert_moves_excluded_genres():
    filters, _, lost = search_eval.convert({"genres_none": ["공포", "로맨스", "스포츠"]}, {})
    assert filters == {"genres_none": [27, 10749]} and lost == ["genre:스포츠"]
    search_eval.build_spec(filters, [], 20)


def test_convert_reports_unknown_keys_and_widened_conditions():
    hard = {
        "media_type": "tv",
        "tv_type_any": ["Scripted", "Reality"],
        "certification_any": ["12", "19"],
        "keywords_any": ["가상"],
        "content_group": "anime",
        "empty_unknown": [],
    }
    filters, _, lost = search_eval.convert(hard, {})
    assert filters == {"media": "tv", "rating_max": "19"}
    assert lost == ["unknown:keywords_any", "approx:tv_type_any", "content_group:anime", "approx:certification_any"]
    assert search_eval.convert({"media_type": "game"}, {})[2] == ["unknown:media_type=game"]
    assert search_eval.convert({"genres_all": ["SF", "코미디"]}, {})[2] == ["approx:genres_all"]
    assert search_eval.convert({"genres_all": ["SF"], "media_type": "movie"}, {})[2] == []


@pytest.mark.parametrize("tv_types", [["Reality"], ["Talk Show", "Reality"], ["Scripted"], ["Miniseries"], ["News"]])
def test_every_tv_kind_condition_is_marked_as_approximation(tv_types):
    """variety·series는 tv_type만으로 정하는 값이 아니라서, 종류 하나로 딱 떨어져 보여도 정답표와 같은 조건이 아니다."""
    assert search_eval.convert({"media_type": "tv", "tv_type_any": tv_types}, {})[2] == ["approx:tv_type_any"]
    assert search_eval.convert({"media_type": "tv", "tv_type_any": []}, {})[2] == []


@pytest.mark.parametrize("media", [None, "movie"])
def test_tv_kind_without_tv_media_is_reported_as_lost(media):
    filters, _, lost = search_eval.convert({"media_type": media, "tv_type_any": ["Reality"]}, {})
    assert "tv_type_any" in lost and filters.get("media") in (None, "movie")


# 아는 키마다 올 수 있는 값의 종류를 놓고 처리 결과를 고정한다. "없음"으로 읽는 값은 키 종류마다 다르다.
INT_KEYS = list(search_eval.INT_KEYS)
LIST_KEYS = ["tv_type_any", "genres_any", "genres_all", "genres_none", "cast_names_any", "origin_country_any"]
TEXT_KEYS = ["media_type", "content_group"]
FLAG_KEYS = list(search_eval.OTT_CODES)
NOT_INT = [True, False, 120.9, 120.0, "120.9", "두 시간", "-5", " 12", [120], {"max": 120}]
NOT_LIST = [True, False, 0, 1, "드라마", "", {"a": 1}, ["드라마", 1], ["드라마", ""], [None], [True]]
NOT_TEXT = [True, False, 0, 1, ["movie"], [], {"a": 1}]
NOT_FLAG = [0, 1, "true", "", [], [True], {"a": 1}]


def test_value_tables_cover_every_known_key():
    """표에서 빠진 키가 없다. 새 키를 KNOWN_KEYS에 더하면 여기서 실패해 표에도 넣게 된다."""
    covered = {*INT_KEYS, *LIST_KEYS, *TEXT_KEYS, *FLAG_KEYS, "original_language", "certification_any"}
    assert covered == set(search_eval.KNOWN_KEYS)


@pytest.mark.parametrize(
    ("keys", "values"),
    [
        (INT_KEYS, NOT_INT),
        (LIST_KEYS, NOT_LIST),
        (TEXT_KEYS, NOT_TEXT),
        (FLAG_KEYS, NOT_FLAG),
        (["original_language"], [True, False, 0, {"a": 1}, ["ko", 1], ["ko", ""], [None]]),
        (["certification_any"], [True, False, 0, "12", "", {"a": 1}, ["12", True], ["12", None], ["12", 1.5]]),
    ],
)
def test_wrong_value_type_is_an_error_not_a_missing_condition(keys, values):
    """자료형이 다른 값은 "조건 없음"으로 읽지 않는다. 변환은 오류이고, 평가는 검색을 부르지 않고 문항 오류로 남긴다."""
    for key in keys:
        for value in values:
            with pytest.raises(ValueError, match=key):
                search_eval.convert({key: value}, PROVIDERS)
            calls = []
            rows, raw = search_eval.evaluate(
                [question("q1", {key: value}, ["movie:1"])], {"q1": [1.0]}, {}, PROVIDERS, set(), recorder(calls), 20
            )
            assert calls == [], (key, value)
            assert rows[0]["status"] == "error", (key, value)
            assert rows[0]["오류"] == f"ValueError: 조건 값의 자료형이 다르다: {key}"  # 값은 오류 문구에 싣지 않는다
            assert rows[0]["Hit@10"] == 0.0 and raw[0]["filters"] == {}


@pytest.mark.parametrize(
    ("keys", "values"),
    [
        (INT_KEYS, [None, ""]),
        (LIST_KEYS, [None, []]),
        (TEXT_KEYS, [None, ""]),
        (FLAG_KEYS, [None, False]),
        (["original_language"], [None, "", []]),
        (["certification_any"], [None, []]),
    ],
)
def test_only_the_listed_values_mean_no_condition(keys, values):
    for key in keys:
        for value in values:
            assert search_eval.convert({key: value}, PROVIDERS) == ({}, [], []), (key, value)


def test_integer_conditions_keep_zero_and_digit_strings():
    hard = {"runtime_min": 0, "release_year_min": "2010", "episodes_max": 10, "seasons_min": None, "runtime_max": ""}
    assert search_eval.convert(hard, {}) == ({"runtime_min": 0, "release_year_min": 2010, "episodes_max": 10}, [], [])
    assert search_eval.convert({"some_new_key": 0}, {})[2] == ["unknown:some_new_key"]  # 0은 값이다


def test_language_accepts_one_string_or_a_list_and_ratings_accept_numbers():
    assert search_eval.convert({"original_language": "ko"}, {})[0] == {"languages": ["ko"]}
    assert search_eval.convert({"original_language": ["ko", "ja"]}, {})[0] == {"languages": ["ko", "ja"]}
    assert search_eval.convert({"certification_any": ["ALL", 12]}, {}) == ({"rating_max": "12"}, [], [])


@pytest.mark.parametrize(
    "query", ["[]", "null", '"문자열"', "{}", '{"hard_filters": null}', '{"hard_filters": []}', '{"hard_filters": "x"}']
)
def test_structured_query_of_the_wrong_shape_is_a_question_error(query):
    calls = []
    item = {**question("q1", {}, ["movie:1"]), "structured_query": query}
    rows, _ = search_eval.evaluate([item], {"q1": [1.0]}, {}, {}, set(), recorder(calls), 20)
    assert calls == [] and rows[0]["status"] == "error"
    assert search_eval.summarize(rows)["문항"] == 1  # 평균에서 빠지지 않는다


def test_exact_rating_lists_are_not_marked_as_approximation():
    assert search_eval.convert({"certification_any": ["전체관람가"]}, {}) == ({"rating_max": "ALL"}, [], [])
    assert search_eval.convert({"certification_any": ["12", "ALL", "15세"]}, {}) == ({"rating_max": "15"}, [], [])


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
    assert result["미판정 작품 수"] == 6  # 상위 10편 중 정답표에도 판정 기록에도 없는 작품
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


def test_precision_and_coverage_use_different_denominators():
    """결과가 2편뿐이고 둘 다 정답이면 P@10은 0.2(분모 10), 판정 커버리지는 1.0(분모는 돌려받은 2편)이다."""
    result = search_eval.score(["movie:1", "movie:2"], {"movie:1", "movie:2"}, {})
    assert (result["P@10"], result["판정 커버리지"], result["미판정 작품 수"]) == (0.2, 1.0, 0)


def test_summary_counts_unjudged_pairs_that_the_rounded_average_hides(tmp_path, monkeypatch):
    """250문항 중 한 문항에 미판정 1편: 평균 커버리지는 반올림해 1.0이지만 미판정 쌍은 정수 1로 남는다.

    오류 문항은 커버리지 평균에서 빠지므로(값 없음) errors로 따로 드러나야 한다.
    """
    full = [
        "movie:1",
        "movie:2",
        "movie:3",
        "movie:4",
        "movie:5",
        "movie:6",
        "movie:7",
        "movie:8",
        "movie:9",
        "movie:10",
    ]
    rows = []
    for n in range(250):
        ranked = [*full[:9], "movie:99"] if n == 0 else full
        rows.append({"qid": f"q{n}", "오류": "", **search_eval.score(ranked, set(full), {})})
    rows.append({"qid": "broken", "오류": "ValueError: 가짜", **search_eval.score([], set(full), {})})
    block = search_eval.summarize(rows)
    assert block["판정 커버리지"] == 1.0 and block["문항"] == 251
    assert sum(row["미판정 작품 수"] for row in rows) == 1
    assert [row["qid"] for row in rows if row["미판정 작품 수"]] == ["q0"]
    assert rows[-1]["판정 커버리지"] is None and rows[-1]["미판정 작품 수"] == 0


def test_score_rejects_duplicate_keys():
    with pytest.raises(ValueError, match="두 번"):
        search_eval.score(["movie:1", "movie:1"], {"movie:1"}, {})


def test_ndcg_is_not_a_lower_bound():
    """돌려받은 상위 10편 안에서만 이상 순위를 만들기 때문에, 판정이 늘면 값이 내려갈 수 있다(README에 적은 한계)."""
    ranked = ["movie:1", "movie:2", "movie:3"]
    before = search_eval.score(ranked, {"movie:1"}, {})["nDCG@10"]
    after = search_eval.score(ranked, {"movie:1"}, {"movie:3": 3})["nDCG@10"]
    assert before == 1.0 and after < before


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
        questions,
        {"문장": [3.0, 4.0]},
        {("q1", "movie:1"): 3, ("q2", "movie:2"): 0},
        {},
        {"movie:2"},
        search,
        20,
        plain,
    )
    vector, spec = calls[0]
    assert vector == [0.6, 0.8]
    assert spec["filters"] == {"media": "movie"} and spec["relevance_limit"] == 20
    assert spec["preference"]["genre_enabled"] is False and spec["excluded_content_ids"] == []
    row = rows[0]
    assert (row["P@10"], row["MRR@10"], row["Recall@20"], row["결과 수"], row["후보 풀"]) == (0.2, 0.5, 0.5, 2, 7)
    assert (row["DB에 없는 정답"], row["손실·근사 조건"], row["오류"]) == (1, "genre:스포츠", "")
    assert raw[0]["relevance"] == ["movie:1", "movie:2"] and raw[0]["famous"] == ["movie:3"]


def test_evaluate_keeps_failed_question_as_zero():
    def search(vector, spec):
        raise RuntimeError("가짜 실패")

    rows, _ = search_eval.evaluate([question("q1", {}, ["movie:1"])], {"q1": [1.0]}, {}, {}, set(), search, 20)
    assert rows[0]["오류"].startswith("RuntimeError") and rows[0]["status"] == "error"
    assert search_eval.summarize(rows)["Hit@10"] == 0.0  # 오류 문항을 평균에서 빼지 않는다


def run_one(result, hard=None, gold=("movie:1",)):
    """실제 판독기(parse_result)로 한 문항을 돌린다. `result`는 보낸 spec을 받아 응답을 만드는 함수다."""
    questions = [question("q1", hard or {}, list(gold))]
    rows, raw = search_eval.evaluate(questions, {"q1": [1.0]}, {}, {}, set(), lambda vector, spec: result(spec), 20)
    return rows[0], raw[0]


def test_valid_contract_result_is_scored():
    row, raw = run_one(lambda spec: make_result(spec, relevance=3, famous=1, preference=0.0))
    assert row["오류"] == "" and row["status"] == "OK" and row["결과 수"] == 3
    assert len(raw["relevance"]) == 3 and len(raw["famous"]) == 1


def test_result_that_breaks_the_contract_is_not_scored():
    """정답 작품이 들어 있어도 status가 OK가 아니거나 같은 작품이 두 번 오면 점수에 넣지 않는다."""

    def bad_status(spec):
        return {**make_result(spec, relevance=3, famous=0, preference=0.0), "status": "DEGRADED"}

    def duplicated(spec):
        result = make_result(spec, relevance=2, famous=0, preference=0.0)
        return {**result, "relevance": [result["relevance"][0], result["relevance"][0]]}

    for result in (bad_status, duplicated, lambda spec: None, lambda spec: {"relevance": [{"content_key": "movie:1"}]}):
        gold = [row["content_key"] for row in make_result(search_eval.build_spec({}, [], 20), 3, 0, 0.0)["relevance"]]
        row, raw = run_one(result, gold=gold)
        assert row["오류"].startswith("SearchError") and row["status"] == "error"
        assert (row["Hit@10"], row["Recall@20"], row["결과 수"], raw["relevance"]) == (0.0, 0.0, 0, [])


def test_question_with_broken_conditions_fails_alone():
    """조건 변환·입력 검사에서 실패한 문항만 오류가 되고 다음 문항은 계속 채점한다."""
    questions = [
        {**question("q1", {}, ["movie:1"]), "structured_query": "{깨진 JSON"},
        question("q2", {"release_year_min": 2020, "release_year_max": 2010}, ["movie:1"]),
        question("q3", {"runtime_max": "두 시간"}, ["movie:1"]),
        question("q3b", {"runtime_max": 120.9}, ["movie:1"]),
        question("q4", {}, ["movie:1"]),
    ]
    vectors = {q["qid"]: [1.0] for q in questions}
    calls = []

    def search(vector, spec):
        calls.append(spec)
        return make_result(spec, relevance=2, famous=0, preference=0.0)

    rows, _ = search_eval.evaluate(questions, vectors, {}, {}, set(), search, 20)
    assert [bool(row["오류"]) for row in rows] == [True, True, True, True, False]
    assert rows[1]["오류"].startswith(SearchError.__name__) and len(calls) == 1  # 깨진 조건으로는 검색하지 않는다


def test_evaluate_stops_when_a_vector_is_missing():
    with pytest.raises(SystemExit, match="q1"):
        search_eval.evaluate([question("q1", {}, ["movie:1"])], {}, {}, {}, set(), lambda v, s: {}, 20)


def test_unit_rejects_zero_vector():
    with pytest.raises(ValueError):
        search_eval.unit([0.0, 0.0])


def test_data_folder_inside_any_git_repository_is_refused(tmp_path):
    with pytest.raises(SystemExit, match="저장소 밖"):
        search_eval.data_folder(Path(search_eval.__file__).parent)  # 이 저장소 안
    other = tmp_path / "other-repo"
    (other / ".git").mkdir(parents=True)
    (other / "data").mkdir()
    with pytest.raises(SystemExit, match="저장소 밖"):
        search_eval.data_folder(other / "data")  # 다른 저장소 안
    link = tmp_path / "link"
    link.symlink_to(other / "data", target_is_directory=True)
    with pytest.raises(SystemExit, match="저장소 밖"):
        search_eval.data_folder(link)  # 링크로 가리켜도 실제 위치로 판단한다
    with pytest.raises(SystemExit, match="없다"):
        search_eval.data_folder(tmp_path / "missing")
    plain_folder = tmp_path / "data"
    plain_folder.mkdir()
    assert search_eval.data_folder(plain_folder) == plain_folder.resolve()


def test_nested_repository_inside_the_data_folder_is_refused(tmp_path, monkeypatch):
    """데이터 폴더 자체는 저장소 밖이어도, 그 안에 있는 다른 저장소로 읽거나 쓰는 길을 막는다."""
    monkeypatch.setattr(search_eval, "Database", FakeDatabase)
    data = tmp_path / "data"
    nested = data / "nested"
    (nested / ".git").mkdir(parents=True)
    (nested / "runs").mkdir()
    write_inputs(data)

    (data / "out").symlink_to(nested / "runs", target_is_directory=True)  # 출력 쪽
    with pytest.raises(SystemExit, match="저장소 밖"):
        search_eval.main(["--data", str(data), "--run", "r1"])
    assert os.listdir(nested / "runs") == []
    (data / "out").unlink()

    write_inputs(nested)  # 입력 쪽
    (data / "questions.csv").unlink()
    (data / "questions.csv").symlink_to(nested / "questions.csv")
    with pytest.raises(SystemExit, match="저장소 밖"):
        search_eval.main(["--data", str(data), "--run", "r1"])
    (data / "questions.csv").unlink()
    write_inputs(data)
    (data / "judgments.csv").symlink_to(nested / "query_vectors.json")
    with pytest.raises(SystemExit, match="저장소 밖"):
        search_eval.main(["--data", str(data), "--run", "r1"])
    assert not (data / "out").exists()

    (data / "judgments.csv").unlink()  # 링크를 치우면 같은 폴더에서 정상 실행된다(막힌 이유가 링크뿐이었다)
    assert search_eval.main(["--data", str(data), "--run", "r1"]) == 0


VECTOR = [1.0, *[0.0] * (search_eval.PROFILE["dimension"] - 1)]  # 서비스 임베딩 차원과 같은 길이


def write_csv(path: Path, header: list[str], rows: list[list]) -> None:
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        writer.writerows(rows)


def write_inputs(folder: Path) -> None:
    rows = [question("q1", {"media_type": "movie", "genres_any": ["스포츠"]}, ["movie:1"], "문장")]
    write_csv(folder / "questions.csv", list(rows[0]), [list(row.values()) for row in rows])
    (folder / "query_vectors.json").write_text(json.dumps({"문장": VECTOR}), encoding="utf-8")


QUESTION_HEADER = ["qid", "question", "question_type", "structured_query", "relevant_content_keys"]
GOOD_QUESTION = ["q1", "문장", "유형", '{"hard_filters": {}}', "movie:1|tv:2"]
GOOD_JUDGMENT = ["q1", "movie:3", "2", "judge"]


def question_row(**changes) -> list:
    return [changes.get(name, value) for name, value in zip(QUESTION_HEADER, GOOD_QUESTION, strict=True)]


def test_good_input_files_load(tmp_path):
    write_csv(tmp_path / "questions.csv", QUESTION_HEADER, [GOOD_QUESTION, question_row(qid="q2")])
    questions = search_eval.load_questions(tmp_path / "questions.csv")
    assert [q["qid"] for q in questions] == ["q1", "q2"]  # 같은 질문 문장을 두 문항이 써도 된다
    header = ["qid", "content_key", "score", "source"]  # 평가 v4 판정 기록처럼 다른 열이 더 있어도 된다
    write_csv(tmp_path / "judgments.csv", header, [GOOD_JUDGMENT, ["q1", "tv:4", "0", ""], ["q9", "movie:3", "3", ""]])
    assert search_eval.load_judgments(tmp_path / "judgments.csv") == {
        ("q1", "movie:3"): 2,
        ("q1", "tv:4"): 0,
        ("q9", "movie:3"): 3,  # 이번 실행에 없는 문항의 판정이 섞여 있어도 된다
    }
    (tmp_path / "query_vectors.json").write_text(
        json.dumps({"문장": VECTOR, "다른 문장": "쓰지 않음"}), encoding="utf-8"
    )
    assert search_eval.load_vectors(tmp_path / "query_vectors.json", questions)["문장"] == VECTOR


@pytest.mark.parametrize(
    ("score", "ok"),
    [("0", True), ("1", True), ("2", True), ("3", True), ("4", False), ("-1", False), ("2.0", False), ("", False)]
    + [(" 2", False), ("02", False), ("true", False), ("３", False), ("10", False)],
)
def test_judgment_score_must_be_a_single_digit_from_0_to_3(tmp_path, score, ok):
    write_csv(tmp_path / "judgments.csv", ["qid", "content_key", "score"], [["q1", "movie:3", score]])
    if ok:
        assert search_eval.load_judgments(tmp_path / "judgments.csv") == {("q1", "movie:3"): int(score)}
    else:
        with pytest.raises(SystemExit, match="judgments.csv 2행: 점수"):
            search_eval.load_judgments(tmp_path / "judgments.csv")


@pytest.mark.parametrize(
    ("header", "rows", "reason"),
    [
        (["qid", "content_key"], [["q1", "movie:3"]], "열이 없다"),
        (["qid", "content_key", "score"], [["q1", "movie:3"]], "칸 수"),
        (["qid", "content_key", "score"], [["q1", "movie:3", "2", "남는 칸"]], "칸 수"),
        (["qid", "content_key", "score"], [["q1", "영화:3", "2"]], "작품 키"),
        (["qid", "content_key", "score"], [["q1", "movie:3 ", "2"]], "작품 키"),
        (["qid", "content_key", "score"], [[" ", "movie:3", "2"]], "문항 번호"),
        (["qid", "content_key", "score"], [["q1", "movie:3", "2"], ["q1", "movie:3", "0"]], "두 번"),
        (["qid", "content_key", "score"], [["q1", "movie:3", "2"], ["q1", "movie:3", "2"]], "두 번"),
    ],
)
def test_broken_judgment_file_is_refused(tmp_path, header, rows, reason):
    write_csv(tmp_path / "judgments.csv", header, rows)
    with pytest.raises(SystemExit, match=reason):
        search_eval.load_judgments(tmp_path / "judgments.csv")


@pytest.mark.parametrize(
    ("rows", "reason"),
    [
        ([question_row(qid="")], "문항 번호"),
        ([question_row(qid=" q1")], "문항 번호"),
        ([GOOD_QUESTION, GOOD_QUESTION], "겹친다"),
        ([question_row(question="  ")], "질문이 비었다"),
        ([question_row(relevant_content_keys="")], "정답 작품"),
        ([question_row(relevant_content_keys="movie:1|")], "정답 작품"),
        ([question_row(relevant_content_keys="movie:1|영화:2")], "정답 작품"),
        ([question_row(relevant_content_keys="movie:1, tv:2")], "정답 작품"),
        ([question_row(relevant_content_keys="movie:1|movie:1")], "두 번"),
        ([GOOD_QUESTION[:-1]], "칸 수"),
    ],
)
def test_broken_question_file_is_refused(tmp_path, rows, reason):
    write_csv(tmp_path / "questions.csv", QUESTION_HEADER, rows)
    with pytest.raises(SystemExit, match=reason):
        search_eval.load_questions(tmp_path / "questions.csv")
    write_csv(tmp_path / "questions.csv", QUESTION_HEADER[:-1], [GOOD_QUESTION[:-1]])
    with pytest.raises(SystemExit, match="열이 없다"):
        search_eval.load_questions(tmp_path / "questions.csv")


@pytest.mark.parametrize(
    "content",
    ["[]", '"문자열"', "{깨진", json.dumps({"문장": VECTOR[:-1]}), json.dumps({"문장": [*VECTOR, 0.0]})]
    + [json.dumps({"문장": bad}) for bad in ("벡터", 1.0, {"a": 1}, ["1.0", *VECTOR[1:]], [True, *VECTOR[1:]], [])]
    + ['{"문장": [NaN' + ", 0.0" * 1023 + "]}", '{"문장": [Infinity' + ", 0.0" * 1023 + "]}"],
)
def test_broken_vector_file_is_refused(tmp_path, content):
    (tmp_path / "query_vectors.json").write_text(content, encoding="utf-8")
    with pytest.raises(SystemExit, match="query_vectors.json"):
        search_eval.load_vectors(
            tmp_path / "query_vectors.json", [dict(zip(QUESTION_HEADER, GOOD_QUESTION, strict=True))]
        )


def write_raw(path: Path, lines: list[str]) -> None:
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


@pytest.mark.parametrize(
    "header",
    [
        "qid,content_key,score,score",
        "qid,qid,content_key,score",
        "qid,content_key,score,",
        "qid,content_key, score,score",
    ]
    + ["qid,content_key,score ,note", "qid,content_key,score,note,note"],
)
def test_duplicate_or_blank_column_names_are_refused(tmp_path, header):
    """같은 이름의 열이 둘이면 뒤 칸이 앞 칸을 덮어, 앞 칸의 범위 밖 점수가 검사를 빠져나간다(F-SE007 잔여)."""
    cells = ["q1", "movie:3", "4", "3", "3"][: header.count(",") + 1]
    write_raw(tmp_path / "judgments.csv", [header, ",".join(cells)])
    with pytest.raises(SystemExit, match="judgments.csv 1행: 열 이름"):
        search_eval.load_judgments(tmp_path / "judgments.csv")
    question_header = ",".join([*QUESTION_HEADER, "relevant_content_keys"])
    write_raw(tmp_path / "questions.csv", [question_header, "q1,문장,유형,{},movie:1,movie:2"])
    with pytest.raises(SystemExit, match="questions.csv 1행: 열 이름"):
        search_eval.load_questions(tmp_path / "questions.csv")


def test_strict_json_refuses_duplicate_keys_and_non_finite_constants():
    assert search_eval.strict_json('{"a": {"b": 1}, "c": [1.5, 2]}') == {"a": {"b": 1}, "c": [1.5, 2]}
    for text in (
        '{"a": 1, "a": 2}',
        '{"a": {"b": 1, "b": 1}}',
        '[{"a": 1, "a": 2}]',
        "[NaN]",
        "[Infinity]",
        "[-Infinity]",
    ):
        with pytest.raises(ValueError):
            search_eval.strict_json(text)


@pytest.mark.parametrize(
    "query",
    [
        '{"hard_filters": {"media_type": "movie"}, "hard_filters": {}}',
        '{"hard_filters": {"runtime_max": 90, "runtime_max": 120}}',
        '{"hard_filters": {"genres_none": ["공포"], "genres_none": []}}',
    ],
)
def test_structured_query_with_duplicate_keys_is_a_question_error(query):
    """같은 조건이 두 번 적힌 문항은 뒤 값으로 조용히 검색하지 않고 그 문항의 오류로 남긴다."""
    calls = []
    item = {**question("q1", {}, ["movie:1"]), "structured_query": query}
    rows, raw = search_eval.evaluate([item], {"q1": [1.0]}, {}, {}, set(), recorder(calls), 20)
    assert calls == [] and rows[0]["status"] == "error" and raw[0]["filters"] == {}


class CountingDatabase:
    """만들어지거나 불리면 기록한다. 입력 파일 문제는 DB에 닿기 전에 끝나야 한다."""

    touched: list[str] = []

    def __init__(self, *args):
        self.touched.append("init")

    def rows(self, statement):
        self.touched.append("rows")
        return FakeDatabase().rows(statement)

    def search(self, vector, spec):
        self.touched.append("search")
        return FakeDatabase().search(vector, spec)


def huge_number_vector() -> str:
    return '{"문장": [' + "1" + "0" * 400 + ", 0.0" * (len(VECTOR) - 1) + "]}"


@pytest.mark.parametrize(
    ("vectors", "judgments"),
    [
        ('{"다른 문장": ' + json.dumps(VECTOR) + "}", None),  # 실행할 문항의 키가 없음
        ('{"문장": null}', None),  # 키는 있지만 값이 비어 있음
        (huge_number_vector(), None),  # float로 바꿀 수 없는 큰 정수
        ('{"문장": ' + json.dumps(VECTOR) + ', "문장": ' + json.dumps(VECTOR) + "}", None),  # 같은 질문이 두 번
        ('{"문장": [1e999' + ", 0.0" * (len(VECTOR) - 1) + "]}", None),  # 무한대로 읽히는 수
        (json.dumps({"문장": VECTOR}), ["qid,content_key,score,score", "q1,movie:3,4,3"]),  # 겹치는 점수 열
    ],
)
def test_input_file_problems_stop_before_the_database_is_touched(tmp_path, monkeypatch, capsys, vectors, judgments):
    write_inputs(tmp_path)
    (tmp_path / "query_vectors.json").write_text(vectors, encoding="utf-8")
    if judgments:
        write_raw(tmp_path / "judgments.csv", judgments)
    CountingDatabase.touched = []
    monkeypatch.setattr(search_eval, "Database", CountingDatabase)
    with pytest.raises(SystemExit, match="입력 파일이 맞지 않는다"):
        search_eval.main(["--data", str(tmp_path), "--run", "r1"])
    assert CountingDatabase.touched == [] and not (tmp_path / "out").exists()


def test_counting_database_is_touched_for_valid_inputs(tmp_path, monkeypatch):
    """대조군: 정상 입력에서는 같은 가짜 DB가 실제로 만들어지고 불린다."""
    write_inputs(tmp_path)
    CountingDatabase.touched = []
    monkeypatch.setattr(search_eval, "Database", CountingDatabase)
    assert search_eval.main(["--data", str(tmp_path), "--run", "r1"]) == 0
    assert CountingDatabase.touched[0] == "init" and "search" in CountingDatabase.touched


def test_input_errors_do_not_print_file_contents(tmp_path):
    """오류 문구에는 파일 이름·행·사유만 있고 문항·작품 키·점수 값은 없다."""
    write_csv(tmp_path / "judgments.csv", ["qid", "content_key", "score"], [["q1", "movie:777", "9"]])
    with pytest.raises(SystemExit) as stopped:
        search_eval.load_judgments(tmp_path / "judgments.csv")
    assert "777" not in str(stopped.value) and "9" not in str(stopped.value).replace("0~3", "")


def test_out_of_range_judgment_stops_the_run_before_any_search(tmp_path, monkeypatch):
    """범위 밖 점수가 "판정 있음"으로 세어져 미판정 0으로 통과하는 일이 없다(F-SE007). 검색도 부르지 않는다."""
    write_inputs(tmp_path)
    calls = []

    class Recording(FakeDatabase):
        def search(self, vector, spec):
            calls.append(spec)
            return super().search(vector, spec)

    monkeypatch.setattr(search_eval, "Database", Recording)
    keys = [row["content_key"] for row in make_result(search_eval.build_spec({}, [], 20), 2, 0, 0.0)["relevance"]]
    write_csv(tmp_path / "judgments.csv", ["qid", "content_key", "score"], [["q1", keys[0], "2"], ["q1", keys[1], "4"]])
    with pytest.raises(SystemExit, match="점수가 0~3"):
        search_eval.main(["--data", str(tmp_path), "--run", "r1"])
    assert calls == [] and not (tmp_path / "out").exists()

    write_csv(tmp_path / "judgments.csv", ["qid", "content_key", "score"], [["q1", keys[0], "2"], ["q1", keys[1], "1"]])
    assert search_eval.main(["--data", str(tmp_path), "--run", "r1"]) == 0  # 대조군: 범위 안이면 같은 입력이 돈다
    summary = json.loads((tmp_path / "out" / "r1" / "summary.json").read_text(encoding="utf-8"))
    assert len(calls) == 1 and summary["unjudged"]["pairs"] == 0 and summary["전체"]["P@10"] == 0.1


class FakeDatabase:
    def __init__(self, *args):
        pass

    def rows(self, statement):
        if "ott_providers" in statement:
            return [["netflix", PROVIDERS["netflix"]]]
        return [["1"]] if "count" in statement else [["movie:1"]]

    def search(self, vector, spec):
        return make_result(spec, relevance=2, famous=0, preference=0.0)


@pytest.mark.parametrize("name", ["/abs/path", "../up", "a/b", "", ".hidden", "이름", "a" * 65])
def test_run_name_must_be_one_plain_path_element(tmp_path, monkeypatch, name):
    write_inputs(tmp_path)
    monkeypatch.setattr(search_eval, "Database", FakeDatabase)
    with pytest.raises(SystemExit, match="실행 이름"):
        search_eval.main(["--data", str(tmp_path), "--run", name])
    assert not (tmp_path / "out").exists()


def test_links_that_leave_the_data_folder_are_refused(tmp_path, monkeypatch):
    """결과 폴더나 입력 파일이 링크로 데이터 폴더 밖을 가리키면 읽지도 쓰지도 않는다."""
    monkeypatch.setattr(search_eval, "Database", FakeDatabase)
    data, elsewhere = tmp_path / "data", tmp_path / "elsewhere"
    data.mkdir()
    elsewhere.mkdir()
    write_inputs(data)
    (data / "out").symlink_to(elsewhere, target_is_directory=True)
    with pytest.raises(SystemExit, match="데이터 폴더 밖"):
        search_eval.main(["--data", str(data), "--run", "r1"])
    assert os.listdir(elsewhere) == []

    (data / "out").unlink()
    write_inputs(elsewhere)
    (data / "questions.csv").unlink()
    (data / "questions.csv").symlink_to(elsewhere / "questions.csv")
    with pytest.raises(SystemExit, match="데이터 폴더 밖"):
        search_eval.main(["--data", str(data), "--run", "r1"])
    assert not (data / "out").exists()


def test_main_writes_files_and_prints_no_scores(tmp_path, monkeypatch, capsys):
    write_inputs(tmp_path)
    monkeypatch.setattr(search_eval, "Database", FakeDatabase)
    assert search_eval.main(["--data", str(tmp_path), "--run", "r1"]) == 0
    summary = json.loads((tmp_path / "out" / "r1" / "summary.json").read_text(encoding="utf-8"))
    assert summary["errors"] == [] and set(summary["inputs"]) == {"questions", "vectors"}
    assert summary["lostConditions"] == {"q1": "genre:스포츠"} and summary["전체"]["문항"] == 1
    assert (tmp_path / "out" / "r1" / "per_question.csv").is_file()
    printed = capsys.readouterr().out
    assert '"문항": 1' in printed and '"오류": 0' in printed and '"손실·근사 문항": 1' in printed
    # 가짜 검색이 돌려준 2편은 정답표(movie:1)에 없고 판정 기록 파일도 없다
    assert summary["unjudged"] == {"pairs": 2, "questions": ["q1"]} and '"미판정 쌍": 2' in printed
    assert summary["전체"]["Hit@10"] == 0.0
    for hidden in ("Hit@10", "MRR@10", "P@10", "Recall@20", "스포츠", "movie:"):
        assert hidden not in printed  # 수치·조건 원문·작품 키는 화면에 찍지 않는다
    with pytest.raises(SystemExit, match="이미 있는"):
        search_eval.main(["--data", str(tmp_path), "--run", "r1"])


def test_summary_hash_is_of_the_question_file_bytes_that_were_read(tmp_path, monkeypatch):
    """요약의 문항 파일 해시는 읽어서 쓴 내용의 해시다. 읽은 직후 파일이 바뀌어도 바뀐 내용을 가리키지 않는다.

    판정 도구는 이 해시로 "검색 때의 문항이 지금과 같은가"를 본다. 파일을 두 번 읽으면 해시가 실제로 쓴 문항과
    달라질 수 있다.
    """
    write_inputs(tmp_path)
    monkeypatch.setattr(search_eval, "Database", FakeDatabase)
    path = (tmp_path / "questions.csv").resolve()
    used = search_eval.digest(path)
    real, done = Path.read_bytes, []

    def read(self):
        raw = real(self)
        if self == path and not done:
            done.append(1)
            self.write_bytes(b"qid\nbroken\n")  # 읽은 직후 다른 내용으로 바뀐 상황. 다시 읽으면 실행이 멈춘다
        return raw

    monkeypatch.setattr(Path, "read_bytes", read)
    assert search_eval.main(["--data", str(tmp_path), "--run", "r1"]) == 0
    monkeypatch.undo()
    summary = json.loads((tmp_path / "out" / "r1" / "summary.json").read_text(encoding="utf-8"))
    assert done and summary["inputs"]["questions"] == used != search_eval.digest(path)
    assert summary["inputs"]["vectors"] == search_eval.digest(tmp_path / "query_vectors.json")


def test_input_files_that_are_not_utf8_are_refused(tmp_path, monkeypatch):
    write_inputs(tmp_path)
    monkeypatch.setattr(search_eval, "Database", FakeDatabase)
    (tmp_path / "questions.csv").write_bytes(b"qid,question\n\xff\xfe,x\n")
    with pytest.raises(SystemExit, match="UTF-8이 아니다"):
        search_eval.main(["--data", str(tmp_path), "--run", "r1"])
    assert not (tmp_path / "out").exists()


# ---------------------------------------------------------------- 튜닝 실험(#93)

EXP = "exp-pop-000"


def experiment_result(spec, weights=(1.0, 0.0, 0.2), popularity=(0.0, 1.0, 0.0), pool=3, policy=EXP):
    """실험 가중치로 점수를 매기고 그 점수로 줄 세운 결과. 기본값에서 서비스 식(0.85·0.15)이면 2번이 1위가 되고,
    실험 식(의미만)이면 1번이 1위가 된다. 두 순서가 달라야 "함수가 돌려준 순서를 지킨다"를 볼 수 있다."""
    raw = make_result(spec, relevance=len(popularity), famous=1, preference=0.0)
    w_sem, w_pop, w_pref = weights
    for row, pop in zip(raw["relevance"], popularity, strict=True):
        parts = row["score_parts"] | {"popularity": pop}
        row["score_parts"] = parts
        row["score"] = w_sem * parts["semantic"] + w_pop * parts["popularity"] + w_pref * parts["preference"]
    raw["relevance"].sort(key=lambda row: (-row["score"], -row["vote_count"], row["content_id"]))
    raw["metadata"] |= {"policy_version": policy, "semantic_pool_size": pool}
    return raw


def experiment(pool=100, weights=(1.0, 0.0, 0.2)):
    return search_eval.Experiment(EXP, weights, pool)


def test_policy_is_swapped_only_after_the_service_input_check():
    spec = search_eval.build_spec({}, [], 20, EXP)
    assert spec["policy_version"] == EXP
    assert search_eval.build_spec({}, [], 20)["policy_version"] == search_eval.POLICY_VERSION


def test_experiment_keeps_the_function_order_and_still_runs_the_service_checks():
    spec = search_eval.build_spec({}, [], 20, EXP)
    raw = experiment_result(spec)
    found = search_eval.parse_experiment(raw, spec, experiment())
    assert [c.content_key for c in found.relevance] == ["movie:101", "movie:102", "movie:103"]
    assert [c.content_key for c in found.famous] == ["movie:121"]
    assert found.policy_version == EXP and found.search_record["semantic_pool_size"] == 3
    # 같은 값을 서비스 식으로 매기면 2번이 1위다. 실험 순서가 서비스 순서와 다르다는 대조
    service = sorted(raw["relevance"], key=lambda row: -search_eval.service_score("relevance", row["score_parts"]))
    assert service[0]["content_key"] == "movie:102"
    assert raw["relevance"][0]["score"] == 0.9  # 원본 결과는 고치지 않는다


def test_experiment_rejects_scores_of_other_weights():
    spec = search_eval.build_spec({}, [], 20, EXP)
    with pytest.raises(ValueError, match="실험 정책의 식"):
        search_eval.parse_experiment(experiment_result(spec), spec, experiment(weights=(0.85, 0.15, 0.2)))


def test_experiment_rejects_another_policy_name_or_a_larger_pool():
    spec = search_eval.build_spec({}, [], 20, EXP)
    with pytest.raises(ValueError, match="정책"):
        search_eval.parse_experiment(experiment_result(spec, policy="rag-rerank-v2"), spec, experiment())
    with pytest.raises(ValueError, match="후보 수"):
        search_eval.parse_experiment(experiment_result(spec, pool=101), spec, experiment())
    with pytest.raises(ValueError, match="후보 수"):
        search_eval.parse_experiment(experiment_result(spec, pool=60), spec, experiment(pool=50))


def test_experiment_accepts_a_pool_above_the_service_limit_when_asked():
    """서비스 검사는 후보 수 100을 넘으면 거절한다. 실험에서 200을 요청했으면 200까지 받는다."""
    spec = search_eval.build_spec({}, [], 20, EXP)
    found = search_eval.parse_experiment(experiment_result(spec, pool=200), spec, experiment(pool=200))
    assert found.search_record["semantic_pool_size"] == 200


def test_experiment_rejects_a_broken_order():
    spec = search_eval.build_spec({}, [], 20, EXP)
    raw = experiment_result(spec)
    raw["relevance"].reverse()
    with pytest.raises(SearchError):
        search_eval.parse_experiment(raw, spec, experiment())


def test_experiment_rejects_what_the_service_check_rejects():
    """실험값 밖의 검사(여기서는 같은 시리즈 두 편)는 서비스 검사가 그대로 잡는다."""
    spec = search_eval.build_spec({}, [], 20, EXP)
    raw = experiment_result(spec)
    for row in raw["relevance"][:2]:
        row["collection_id"] = 7
    with pytest.raises(SearchError):
        search_eval.parse_experiment(raw, spec, experiment())


def test_p_at_3_counts_the_first_three_only():
    result = search_eval.score(["movie:1", "movie:2", "movie:3", "movie:4"], {"movie:1", "movie:4"}, {"movie:2": 2})
    assert result["P@3"] == pytest.approx(2 / 3)
    assert search_eval.score(["movie:1"], {"movie:1"}, {})["P@3"] == pytest.approx(1 / 3)  # 분모는 3


def test_fame_counts_obscure_titles_and_the_median():
    votes = [0, 5, 9, 10, None, 100, 1000, 3, 50, 20, 7]
    result = search_eval.fame(votes)
    assert result["10표 미만(상위 3)"] == 1.0
    assert result["10표 미만(상위 10)"] == 0.5  # 0·5·9·없음(0)·3 = 5편
    assert result["투표 수 중앙값(상위 10)"] == 9.5
    assert search_eval.fame([]) == dict.fromkeys(search_eval.FAME)


def test_summary_averages_fame_only_over_questions_with_results():
    rows = [
        {**dict.fromkeys(search_eval.METRICS, 0.0), "판정 커버리지": None, **search_eval.fame([])},
        {**dict.fromkeys(search_eval.METRICS, 1.0), "판정 커버리지": 1.0, **search_eval.fame([1, 2, 3])},
    ]
    block = search_eval.summarize(rows)
    assert block["P@3"] == 0.5 and block["10표 미만(상위 3)"] == 1.0 and block["투표 수 중앙값(상위 10)"] == 2.0


class ExperimentDatabase(FakeDatabase):
    pools: list = []

    def search(self, vector, spec, pool=None):
        self.pools.append((pool, spec["policy_version"]))
        return experiment_result(spec, pool=pool or 3, policy=spec["policy_version"])

    def policy_weights(self, policy):
        return (1.0, 0.0, 0.2)


def test_main_runs_an_experiment_and_records_it(tmp_path, monkeypatch):
    write_inputs(tmp_path)
    ExperimentDatabase.pools = []
    monkeypatch.setattr(search_eval, "Database", ExperimentDatabase)
    assert search_eval.main(["--data", str(tmp_path), "--run", "e1", "--policy", EXP, "--pool", "50"]) == 0
    summary = json.loads((tmp_path / "out" / "e1" / "summary.json").read_text(encoding="utf-8"))
    assert summary["errors"] == [] and ExperimentDatabase.pools == [(50, EXP)]
    assert summary["policy"] == EXP and summary["experiment"] == {
        "policy": EXP,
        "weights": {"semantic": 1.0, "popularity": 0.0, "preference": 0.2},
        "pool": 50,
        "function": search_eval.EXPERIMENT_FUNCTION,
    }
    line = json.loads((tmp_path / "out" / "e1" / "results.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert line["relevance"][0] == "movie:101" and len(line["relevanceVotes"]) == 3


def test_main_without_options_records_no_experiment(tmp_path, monkeypatch):
    write_inputs(tmp_path)
    monkeypatch.setattr(search_eval, "Database", FakeDatabase)
    assert search_eval.main(["--data", str(tmp_path), "--run", "r1"]) == 0
    summary = json.loads((tmp_path / "out" / "r1" / "summary.json").read_text(encoding="utf-8"))
    assert "experiment" not in summary and summary["policy"] == search_eval.POLICY_VERSION
    assert "P@3" in summary["전체"] and "10표 미만(상위 10)" in summary["전체"]


@pytest.mark.parametrize(("args", "message"), [(["--pool", "0"], "1~1000"), (["--pool", "10"], "--limit 이상")])
def test_pool_out_of_range_stops_before_the_database(tmp_path, monkeypatch, args, message):
    write_inputs(tmp_path)
    monkeypatch.setattr(search_eval, "Database", ExperimentDatabase)
    with pytest.raises(SystemExit, match=message):
        search_eval.main(["--data", str(tmp_path), "--run", "e2", *args])
    assert not (tmp_path / "out").exists()


def test_docker_search_calls_the_experiment_function_with_the_pool(monkeypatch):
    db = search_eval.Database("box", "content_db", "catalog")
    statements = []
    monkeypatch.setattr(db, "rows", lambda statement: statements.append(statement) or [["{}"]])
    db.search([0.5], {"a": 1}, 50)
    db.search([0.5], {"a": 1})
    assert "rag.search_contents_v2_exp(" in statements[0] and statements[0].endswith("::jsonb, 50);")
    assert "rag.search_contents_v2(" in statements[1] and statements[1].endswith("::jsonb);")


@pytest.mark.parametrize(
    ("rows", "message"),
    [([], "DB에 없다"), ([["0.85", "0.15", "0", "shift_scale_v1"]], "minmax_pool_v1")],
)
def test_policy_weights_refuse_missing_or_v1_policies(monkeypatch, rows, message):
    db = search_eval.Database("box", "content_db", "catalog")
    monkeypatch.setattr(db, "rows", lambda statement: rows)
    with pytest.raises(SystemExit, match=message):
        db.policy_weights(EXP)


def test_policy_weights_refuse_names_that_could_break_the_sql(monkeypatch):
    db = search_eval.Database("box", "content_db", "catalog")
    monkeypatch.setattr(db, "rows", lambda statement: pytest.fail("DB를 부르면 안 된다"))
    with pytest.raises(SystemExit, match="정책 이름"):
        db.policy_weights("x'; drop table y; --")
    monkeypatch.setattr(db, "rows", lambda statement: [["1.0000", "0.0000", "0.2000", "minmax_pool_v1"]])
    assert db.policy_weights(EXP) == (1.0, 0.0, 0.2)  # 비활성 실험 정책도 받는다(활성 여부는 묻지 않는다)


def test_policy_only_runs_the_experiment_function_with_the_service_pool(tmp_path, monkeypatch):
    """--policy만 주면 후보 수는 서비스와 같은 100이고, 비활성 정책을 받는 실험용 함수를 부른다."""
    write_inputs(tmp_path)
    ExperimentDatabase.pools = []
    monkeypatch.setattr(search_eval, "Database", ExperimentDatabase)
    assert search_eval.main(["--data", str(tmp_path), "--run", "e3", "--policy", EXP]) == 0
    summary = json.loads((tmp_path / "out" / "e3" / "summary.json").read_text(encoding="utf-8"))
    assert ExperimentDatabase.pools == [(100, EXP)] and summary["experiment"]["pool"] == 100
