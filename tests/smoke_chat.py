"""Run inside chat fixture-token container with /workspace on PYTHONPATH."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from uuid import uuid4

import httpx
import jwt
from tests.local_fixtures import GENRES, SYSTEM


def main():
    actor, user = str(uuid4()), str(uuid4())
    now = datetime.now(UTC)
    token = jwt.encode(
        {
            # chat tests/local_fixtures.py token()과 같은 클레임(chat#12 이후 인증 계약)
            "sub": user,
            "actor_id": actor,
            "fid": str(uuid4()),
            "typ": "access",
            "roles": ["USER"],
            "iat": now,
            "exp": now + timedelta(minutes=15),
            "iss": "ureka-auth",
        },
        Path("/fixtures/private.pem").read_text(),
        algorithm="RS256",
    )
    with httpx.Client(base_url="http://api:8080", headers={"Authorization": "Bearer " + token}, timeout=20) as client:
        try:
            persona = client.post(
                "/api/chat/v1/personas", json={"genreIds": GENRES}, headers={"Idempotency-Key": str(uuid4())}
            ).json()["data"]["persona"]["personaId"]
            for text, expects_result in [("[mock:out] 안녕", False), ("추천해줘", True)]:
                r = client.post(
                    f"/api/chat/v1/personas/{persona}/chat-requests",
                    json={"text": text},
                    headers={"Idempotency-Key": str(uuid4())},
                )
                assert r.status_code == 200 and "event: done" in r.text
                assert ("event: result" in r.text) == expects_result
                if expects_result:
                    data = [
                        json.loads(x[6:])
                        for x in r.text.splitlines()
                        if x.startswith("data: ") and '"recommendation"' in x
                    ][0]
                    assert len(data["recommendation"]["items"]) >= 1
            r = client.post(
                "/api/chat/v1/recommendations",
                json={"personaId": SYSTEM, "genreIds": GENRES},
                headers={"Idempotency-Key": str(uuid4())},
            )
            assert r.status_code == 201
            with httpx.Client(
                base_url="http://recommend-search:8000", headers={"X-Internal-Token": "local-fixture-internal-only"}
            ) as rec:
                body = {
                    "contractVersion": "recommend-rag-v1",
                    "requestId": "integration",
                    "deadlineAt": (now + timedelta(seconds=12)).isoformat(),
                    "requestKind": "CHAT",
                    "query": "movie",
                    "preferences": {"genreIds": [], "ottProviderIds": [], "eraIds": []},
                    "conditions": {},
                    "finalOverrides": {},
                    "previousInterpretation": None,
                    "excludedContentIds": [],
                    "targetCount": 3,
                }
                response = rec.post("/internal/v1/recommendations", json=body)
                assert response.status_code == 200 and response.json()["metadata"]["mock"] is True
        finally:
            cleanup = client.put(
                "/internal/v1/subject-cleanups/" + str(uuid4()),
                json={"subjectKind": "MEMBER", "subjectId": user, "actorId": actor},
                headers={"X-Internal-Token": "local-fixture-internal-only"},
            )
            assert cleanup.status_code == 204
    print(
        "PASS actual chat -> recommend HTTP (rag-v1): out-of-scope chat, RAG chat, genre recommendation, mock metadata"
    )


if __name__ == "__main__":
    main()
