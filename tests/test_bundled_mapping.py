"""이미지에 함께 넣는 매핑 파일(`app/mappings/genre-map-v1.json`) 시험.

배포 차트가 파일을 마운트하지 못해 서버는 이 파일을 `MAPPING_FILE=/app/app/mappings/genre-map-v1.json`으로 쓴다.
값의 근거: 장르는 content V16의 매핑 스냅샷 `genre-map-v1`(드라마 18·스릴러 53·범죄 80), 시대 선택지 ID는 content V4,
시대 날짜 구간은 ureka-docs #111(검색 함수 v2 정의서 3.2절)의 제안 표다.
서버 DB가 같은 마이그레이션을 반영했는지는 CN이 확인한다.
"""

from pathlib import Path

from app.config import Settings
from app.mapping import era_kind, load_rules

BUNDLED = Path(__file__).resolve().parents[1] / "app" / "mappings" / "genre-map-v1.json"


def rules():
    return load_rules(Settings(mapping_file=str(BUNDLED)))


def test_bundled_mapping_loads_with_the_startup_check():
    data = rules()
    assert data["mappingVersion"] == "genre-map-v1"


def test_genres_match_the_content_v16_snapshot():
    genres = rules()["genres"]
    assert {key: entry["anyGenreIds"] for key, entry in genres.items()} == {
        "00000000-0000-7000-8000-000000000111": [18],
        "00000000-0000-7000-8000-000000000112": [53],
        "00000000-0000-7000-8000-000000000115": [80],
    }
    assert all(entry["groupOptionId"] == "00000000-0000-7000-8000-000000000101" for entry in genres.values())


def test_all_five_era_options_of_content_v4_are_mapped():
    eras = rules()["eras"]
    assert eras == {
        "00000000-0000-7000-8000-000000000121": {"from": "2020-01-01", "to": "2029-12-31"},
        "00000000-0000-7000-8000-000000000122": {"from": "2010-01-01", "to": "2019-12-31"},
        "00000000-0000-7000-8000-000000000123": {"from": "2000-01-01", "to": "2009-12-31"},
        "00000000-0000-7000-8000-000000000124": {"from": "1990-01-01", "to": "1999-12-31"},
        "00000000-0000-7000-8000-000000000125": {"noPreference": True},  # 상관없어요
    }
    assert [era_kind(entry) for entry in eras.values()] == ["range"] * 4 + ["none"]
