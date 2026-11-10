import math
from datetime import datetime
from uuid import UUID

from fastapi import FastAPI

from app import database
from app.config import Settings
from app.embedding import embed, remaining
from app.errors import SearchError
from app.mapping import PROFILE, build_spec, load_rules
from app.schemas import SearchRequest


def project(result: dict, spec: dict, target: int) -> dict:
    try:
        meta = result["metadata"]
        if result["contract_version"] != "rag-search-v1" or result["status"] != "OK":
            raise ValueError()
        for name in ("mapping_version", "policy_version", "embedding_profile"):
            if meta[name] != spec[name]:
                raise ValueError()
        items = result["items"]
        if not isinstance(items, list) or len(items) > spec["candidate_limit"] or meta["result_count"] != len(items):
            raise ValueError()
        candidates, seen, order = [], set(), []
        for item in items:
            identity = str(UUID(item["content_id"]))
            score = item["final_score"]
            if (
                identity in seen
                or identity in spec["excluded_content_ids"]
                or type(score) not in {float, int}
                or not math.isfinite(score)
            ):
                raise ValueError()
            if item["media_type"] not in {"movie", "tv"}:
                raise ValueError()
            seen.add(identity)
            order.append((-score, identity))
            candidates.append({"contentId": identity, "evidence": ["검색 정책 순위에 따라 선정"]})
        if order != sorted(order):
            raise ValueError()
        candidates = candidates[:target]
        return {
            "contractVersion": "recommend-search-v2",
            "candidates": candidates,
            "metadata": {
                "resultCount": len(candidates),
                "mappingVersion": meta["mapping_version"],
                "policyVersion": meta["policy_version"],
                "embeddingProfile": meta["embedding_profile"],
            },
        }
    except (KeyError, TypeError, ValueError):
        raise SearchError(503, "COMMON_SERVICE_UNAVAILABLE") from None


async def run(app: FastAPI, settings: Settings, request: SearchRequest, deadline: datetime) -> dict:
    remaining(deadline)
    if settings.mock_mode:
        ids = [str(UUID(x)) for x in settings.mock_content_ids if x not in request.excludedContentIds]
        if len(set(ids)) != len(ids):
            raise SearchError(503, "COMMON_SERVICE_UNAVAILABLE")
        picks = [{"contentId": x, "evidence": ["합성 검색 후보"]} for x in ids[: request.targetCount]]
        return {
            "contractVersion": "recommend-search-v2",
            "candidates": picks,
            "metadata": {
                "resultCount": len(picks),
                "mappingVersion": "synthetic-v1",
                "policyVersion": "synthetic-v1",
                "embeddingProfile": PROFILE,
                "mock": True,
            },
        }
    rules = load_rules(settings)
    spec = build_spec(request, rules, settings.candidate_limit)
    vector, attempts = await embed(app, settings, request.query, deadline, request.requestId)
    result = await database.search(settings, vector, spec, deadline)
    remaining(deadline)
    response = project(result, spec, request.targetCount)
    response["metadata"]["embeddingAttempts"] = attempts
    return response
