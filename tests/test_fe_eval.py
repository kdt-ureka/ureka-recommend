"""후속 요청 끝까지 연결 평가 도구 시험(이슈 #107). 서비스·모델·DB를 부르지 않는다."""

import json

import pytest

# 이미지 안 시험 단계에는 eval/이 복사되지 않는다(Dockerfile). 그때는 건너뛴다.
fe_run = pytest.importorskip("eval.fe_run")
fe_score = pytest.importorskip("eval.fe_score")


def conversation(cid="FE-001", group="release", turns=2):
    return {
        "cid": cid,
        "group": group,
        "onboarding": {"genres": ["스릴러", "드라마", "코미디"], "otts": ["넷플릭스"]},
        "turns": [
            {
                "text": f"합성 문장 {cid} {n}",
                "expect": {"responseType": "RECOMMEND", "filters": {}, "mustNotInResults": {}, "releasedWords": []},
            }
            for n in range(turns)
        ],
        "note": "합성",
    }


def write(tmp_path, rows):
    path = tmp_path / fe_run.DATASET
    path.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")
    return path


# ---------------------------------------------------------------- 실행 도구


def test_approve_needs_turn_count():
    assert fe_run.parse_approve("turns80") == 80
    for bad in ("", "calls80", "turns0", "turns-1", "80"):
        with pytest.raises(SystemExit):
            fe_run.parse_approve(bad)


def test_dataset_loads_and_filters_by_cid(tmp_path):
    path = write(tmp_path, [conversation("FE-001"), conversation("FE-002", turns=3)])
    assert [row["cid"] for row in fe_run.load_dataset(path, set())] == ["FE-001", "FE-002"]
    assert [row["cid"] for row in fe_run.load_dataset(path, {"FE-002"})] == ["FE-002"]
    with pytest.raises(SystemExit):
        fe_run.load_dataset(path, {"FE-009"})


@pytest.mark.parametrize(
    "change",
    [
        {"cid": "X-1"},
        {"group": "unknown"},
        {"turns": []},
        {"onboarding": {"genres": ["스릴러"], "otts": []}},
    ],
)
def test_dataset_rejects_bad_rows_without_printing_text(tmp_path, change):
    path = write(tmp_path, [conversation() | change])
    with pytest.raises(SystemExit) as error:
        fe_run.load_dataset(path, set())
    assert "합성 문장" not in str(error.value)  # 문장 내용은 오류에 나오지 않는다


def test_duplicate_cid_is_rejected(tmp_path):
    with pytest.raises(SystemExit):
        fe_run.load_dataset(write(tmp_path, [conversation(), conversation()]), set())


def test_onboarding_names_resolve_to_first_matching_option():
    catalogs = {
        "genres": [{"label": "스릴러", "id": "g1"}, {"label": "스릴러", "id": "g9"}, {"label": "드라마", "id": "g2"},
                   {"label": "코미디", "id": "g3"}],
        "otts": [{"label": "넷플릭스", "ottProviderId": "o1"}],
    }  # fmt: skip
    assert fe_run.resolve_onboarding(conversation(), catalogs) == (["g1", "g2", "g3"], ["o1"])
    with pytest.raises(SystemExit):
        fe_run.resolve_onboarding(conversation(), {"genres": [], "otts": []})


def test_sse_stops_at_done():
    lines = [
        b"event: accepted\n", b'data: {"chatRequestId": "r1"}\n', b"\n",
        b"event: result\n", b'data: {"recommendation": {"items": []}}\n',
        b"event: done\n", b'data: {"ok": true}\n',
        b"event: delta\n", b'data: {"late": true}\n',
    ]  # fmt: skip
    assert [name for name, _ in fe_run.parse_sse(lines)] == ["accepted", "result", "done"]


def test_turn_result_reads_cards_and_run_record():
    events = [
        ("accepted", {"chatRequestId": "r1", "conversationId": "c1"}),
        ("result", {"recommendation": {"items": [{"content": {"contentId": "a"}}], "shortage": True}}),
        ("done", {}),
    ]
    record = {
        "notice": "n",
        "previous": {"intent": "recommend"},
        "execution_versions": {
            "responseType": "RECOMMEND",
            "interpretation": {"filters": {"media": "movie"}},
            "recommend": {"promptVersions": {"interpret": "x"}, "execution": {"search": {}}},
        },
    }
    line = fe_run.turn_result(conversation(), 2, 7.5, events, record)
    assert line["contentIds"] == ["a"] and line["shortage"] is True and line["responseType"] == "RECOMMEND"
    assert line["interpretation"] == {"filters": {"media": "movie"}} and line["hadPrevious"] and line["error"] is None


def test_turn_result_keeps_error_code_only():
    line = fe_run.turn_result(conversation(), 1, 13.0, [("error", {"code": "AI_TIMEOUT", "message": "x"})], None)
    assert line["error"] == {"code": "AI_TIMEOUT"} and line["contentIds"] == [] and line["responseType"] is None


def test_run_record_rejects_non_uuid_ids():
    assert fe_run.run_record("container", "'; DROP TABLE x; --") is None


# ---------------------------------------------------------------- 채점 도구


def content(**changes):
    base = {
        "content_id": "a",
        "title": "합성",
        "original_title": None,
        "media_type": "movie",
        "content_type": "MOVIE",
        "language": "ko",
        "runtime": 100,
        "genres": [53],
        "countries": ["KR"],
    }
    return base | changes


def test_filter_comparison_ignores_order_and_empty_values():
    assert fe_score.filter_diff({"genresAny": [53, 80]}, {"genresAny": [80, 53], "people": [], "scopeNote": None}) == []
    assert fe_score.filter_diff({"media": "movie"}, {"media": "series"}) == ["media"]
    assert fe_score.filter_diff({"countriesNone": ["CN"]}, {}) == ["countriesNone"]


def test_violations_cover_exclusions_inclusions_media_and_runtime():
    filters = {"genresNone": [27], "countriesNone": ["CN"], "languagesNone": ["ja"], "media": "movie", "runtimeMax": 90}
    assert fe_score.violations(filters, {}, content(runtime=80)) == []
    found = fe_score.violations(filters, {}, content(genres=[27, 53], countries=["CN"], language="ja", runtime=120))
    assert found == ["genreExcluded", "countryExcluded", "languageExcluded", "runtimeMax"]
    assert fe_score.violations({"media": "variety"}, {}, content(media_type="tv")) == ["media"]
    assert fe_score.violations({"media": "series"}, {}, content(media_type="tv", content_type="MOVIE")) == []
    assert fe_score.violations({"genresAny": [10749]}, {}, content()) == ["genresAny"]


def test_must_not_list_catches_things_not_in_filters():
    assert fe_score.violations({}, {"genres": [53]}, content()) == ["genreExcluded"]
    assert fe_score.violations({}, {"titles": ["합성"]}, content()) == ["titleExcluded"]


def test_runtime_is_checked_only_for_movies():
    assert fe_score.violations({"runtimeMax": 30}, {}, content(media_type="tv", content_type="MOVIE")) == []


def test_residue_finds_released_words_in_search_sentence():
    interpretation = {"semanticQuery": "일본 감성의 잔잔한 영화"}
    assert fe_score.residue(["일본", "90분"], interpretation) == ["일본"]
    assert fe_score.residue(["일본"], None) == []


def test_score_turn_and_summary():
    expect = {
        "responseType": "RECOMMEND",
        "filters": {"media": "movie", "genresNone": [27]},
        "mustNotInResults": {},
        "releasedWords": ["시간"],
    }
    result = {
        "responseType": "RECOMMEND",
        "interpretation": {"filters": {"media": "movie", "genresNone": [27]}, "semanticQuery": "스릴러 영화"},
        "contentIds": ["a", "b", "z"],
        "seconds": 8.0,
        "shortage": False,
        "error": None,
    }
    contents = {"a": content(), "b": content(content_id="b", genres=[27])}
    scored = fe_score.score_turn(expect, result, contents)
    assert scored["filtersOk"] and scored["violated"] and scored["residue"] == []
    assert scored["violations"] == [[], ["genreExcluded"], ["unknownContent"]]
    summary = fe_score.summarize([{"cid": "FE-001", "group": "release", "turn": 1} | scored])
    assert summary["filtersOk"] == 1 and summary["violatedTurns"] == 1 and summary["byGroup"]["release"]["turns"] == 1


def test_wrong_response_type_is_not_a_filter_pass():
    expect = {"responseType": "CONDITION_NOTICE", "filters": {}, "mustNotInResults": {}, "releasedWords": []}
    scored = fe_score.score_turn(expect, {"responseType": "RECOMMEND", "interpretation": {"filters": {}}}, {})
    assert scored["typeOk"] is False and scored["filtersOk"] is False


def test_seconds_median_averages_two_middle_values():
    base = {"group": "release", "typeOk": True, "filtersOk": True, "violated": False, "violations": []}
    rows = [base | {"seconds": s, "residue": [], "error": None, "shortage": False} for s in (5.07, 5.27)]
    summary = fe_score.summarize(rows)
    assert summary["secondsMedian"] == pytest.approx(5.17) and summary["secondsMax"] == 5.27


def test_genre_ids_match_across_movie_and_tv_numbers():
    # 서비스는 드라마를 [18, 10766]으로, SF를 [878, 10765]로 적는다. 정답이 영화 번호 하나여도 같은 장르다.
    assert fe_score.filter_diff({"genresAny": [18]}, {"genresAny": [18, 10766]}) == []
    assert fe_score.filter_diff({"genresNone": [878]}, {"genresNone": [878, 10765]}) == []
    series = {"media": "series"}
    assert fe_score.filter_diff({"genresAll": [878]} | series, {"genresAll": [10765]} | series) == []
    assert fe_score.filter_diff({"genresAny": [18]}, {"genresAny": [18, 35]}) == ["genresAny"]


def test_tv_only_genre_number_satisfies_genre_condition():
    row = content(genres=[10766])
    row["media_type"], row["content_type"] = "tv", "SERIES"
    assert "genresAny" not in fe_score.violations({"genresAny": [18]}, {}, row)
    assert "genreExcluded" in fe_score.violations({"genresNone": [18]}, {}, row)


def test_notice_turn_record_comes_from_message(monkeypatch):
    calls = []

    def fake_psql(container, database, query):
        calls.append(query)
        if "recommendation_runs" in query:
            return []
        return [{"status": "COMPLETED", "notice": {"code": "EPISODE_TARGET_UNSUPPORTED"},
                 "execution_versions": {"responseType": "CONDITION_NOTICE"}, "previous": None}]  # fmt: skip

    monkeypatch.setattr(fe_run, "psql", fake_psql)
    record = fe_run.run_record("db", "0" * 8 + "-0000-0000-0000-" + "0" * 12)
    assert record["execution_versions"]["responseType"] == "CONDITION_NOTICE" and len(calls) == 2


def test_notice_turn_is_scored_by_response_type_only():
    expect = {"responseType": "CONDITION_NOTICE", "filters": {"scopeNote": "episode"}}
    expect |= {"mustNotInResults": {}, "releasedWords": []}
    got = {"responseType": "CONDITION_NOTICE", "interpretation": {"filters": {"scopeNote": "episode", "seasonsMin": 2}}}
    assert fe_score.score_turn(expect, got, {})["filtersOk"] is True
    got["responseType"] = "RECOMMEND"
    assert fe_score.score_turn(expect, got, {})["filtersOk"] is False
