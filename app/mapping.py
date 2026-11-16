import json
from datetime import date
from pathlib import Path
from uuid import UUID

from app.config import Settings
from app.errors import SearchError
from app.schemas import Preferences, PublicConditions

PROFILE = {
    "model": "gemini-embedding-001",
    "dimension": 1024,
    "document_format": "title_text",
    "query_task": "RETRIEVAL_QUERY",
    "document_task": "RETRIEVAL_DOCUMENT",
}


def load_rules(settings: Settings) -> dict:
    try:
        rules = json.loads(Path(settings.mapping_file).read_text())
        if (
            not isinstance(rules["mappingVersion"], str)
            or not rules["mappingVersion"]
            or not isinstance(rules["policyVersion"], str)
            or not rules["policyVersion"]
            or rules["embeddingProfile"] != PROFILE
            or not isinstance(rules["genres"], dict)
            or not isinstance(rules["eras"], dict)
            or not isinstance(rules["activeOttProviderIds"], list)
        ):
            raise ValueError()
        return rules
    except (OSError, KeyError, TypeError, ValueError):
        raise SearchError(503, "COMMON_SERVICE_UNAVAILABLE") from None


def build_spec(
    preferences: Preferences, conditions: PublicConditions, excluded: list[str], rules: dict, limit: int
) -> dict:
    """rag-search-v1 검색 함수 입력을 만든다. 실제 검색 어댑터가 연결될 때 쓴다(지금은 호출하는 곳 없음)."""
    # These conditions have no agreed fields in rag-search-v1. Never silently drop them.
    if (
        conditions.situationIds
        or conditions.moodIds
        or conditions.minRuntimeMinutes is not None
        or conditions.maxRuntimeMinutes is not None
    ):
        raise SearchError(503, "COMMON_SERVICE_UNAVAILABLE")
    selected = conditions.genreIds or preferences.genreIds
    if not selected:
        raise SearchError(400, "COMMON_INVALID_INPUT")
    groups = {}
    try:
        for identity in selected:
            entry = rules["genres"][identity]
            group = str(UUID(entry["groupOptionId"]))
            required = entry["mustGenreIds"]
            any_genres = entry["anyGenreIds"]
            if not any_genres or any(type(x) is not int or x < 1 for x in [*required, *any_genres]):
                raise ValueError()
            media = entry["mediaTypes"]
            if not media or not set(media) <= {"movie", "tv"}:
                raise ValueError()
            current = groups.setdefault(
                group,
                {
                    "group_option_id": group,
                    "selected_option_ids": [],
                    "media_types": media,
                    "must_genre_ids": required,
                    "any_genre_ids": [],
                },
            )
            if current["media_types"] != media or current["must_genre_ids"] != required:
                raise ValueError()
            current["selected_option_ids"] = list(
                dict.fromkeys([*current["selected_option_ids"], str(UUID(entry["selectedOptionId"]))])
            )
            current["any_genre_ids"] = sorted(set(current["any_genre_ids"] + any_genres))
        eras = [rules["eras"][identity] for identity in preferences.eraIds]
        for era in eras:
            if set(era) != {"from", "to"} or date.fromisoformat(era["from"]) > date.fromisoformat(era["to"]):
                raise ValueError()
        providers = [x for x in preferences.ottProviderIds if x in rules["activeOttProviderIds"]]
        if preferences.ottProviderIds and not providers:
            raise SearchError(400, "COMMON_INVALID_INPUT")
        return {
            "contract_version": "rag-search-v1",
            "mapping_version": rules["mappingVersion"],
            "policy_version": rules["policyVersion"],
            "embedding_profile": PROFILE,
            "filter_groups": list(groups.values()),
            "release_date_ranges": eras,
            "ott_provider_ids": providers,
            "excluded_content_ids": excluded,
            "region": "KR",
            "offer_type": "flatrate",
            "candidate_limit": limit,
        }
    except (KeyError, TypeError, ValueError):
        raise SearchError(503, "COMMON_SERVICE_UNAVAILABLE") from None
