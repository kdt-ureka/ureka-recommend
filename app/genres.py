"""해석 프롬프트의 공통 장르 23개와 TMDB 장르 번호.

장르 이름 목록은 채택 설계(catalog_v4.py, 프롬프트 전략 11-2)를 따른다. 번호는 TMDB 장르 ID다.
영화와 TV는 일부 장르 번호가 다르다(TV는 "Sci-Fi & Fantasy"처럼 두 장르를 한 번호로 묶음).
"""

MOVIE_IDS = {
    "SF": 878,
    "TV 영화": 10770,
    "가족": 10751,
    "공포": 27,
    "다큐멘터리": 99,
    "드라마": 18,
    "로맨스": 10749,
    "모험": 12,
    "미스터리": 9648,
    "범죄": 80,
    "서부": 37,
    "스릴러": 53,
    "애니메이션": 16,
    "액션": 28,
    "역사": 36,
    "음악": 10402,
    "전쟁": 10752,
    "코미디": 35,
    "판타지": 14,
}
# TV에만 있는 번호(영화와 같은 번호를 쓰는 장르는 적지 않음)
TV_EXTRA_IDS = {
    "SF": [10765],
    "판타지": [10765],
    "액션": [10759],
    "모험": [10759],
    "전쟁": [10768],
    "드라마": [10766],
    "리얼리티": [10764],
    "토크쇼": [10767],
    "뉴스": [10763],
    "어린이": [10762],
}
COMMON_GENRES = [*MOVIE_IDS, "리얼리티", "토크쇼", "뉴스", "어린이"]


# TV에서는 영화 번호 대신 쓰는 번호(TMDB TV는 "Sci-Fi & Fantasy"처럼 묶음). 드라마 18은 TV에도 있다.
TV_REPLACEMENT_IDS = {"SF": 10765, "판타지": 10765, "액션": 10759, "모험": 10759, "전쟁": 10768}


def any_ids(names: list[str], tv: bool = False) -> list[int]:
    """'하나라도 맞으면'·'빼기' 조건: 영화와 TV 번호를 모두 넣는다(tv는 받기만 하고 쓰지 않는다)."""
    ids = []
    for name in names:
        ids += ([MOVIE_IDS[name]] if name in MOVIE_IDS else []) + TV_EXTRA_IDS.get(name, [])
    return sorted(set(ids))


def all_ids(names: list[str], tv: bool = False) -> list[int]:
    """'모두 포함' 조건: 장르마다 번호 하나. 매체가 TV(series·variety·tv)면 TV 번호, 아니면 영화 번호.

    영화·TV를 함께 찾는 조건("SF(영화 878 또는 TV 10765)이면서 액션")은 번호 목록으로 정확히 표현할 수 없다.
    매체가 정해지지 않았을 때는 영화 번호를 쓴다(공통 스키마 보완 제안 대상).
    """
    if tv:
        return sorted({TV_REPLACEMENT_IDS.get(n) or MOVIE_IDS.get(n) or TV_EXTRA_IDS[n][0] for n in names})
    return sorted({MOVIE_IDS[name] if name in MOVIE_IDS else TV_EXTRA_IDS[name][0] for name in names})
