import logging

import pytest

from app.config import Settings


def token(settings):
    value = settings.internal_service_token
    return value.get_secret_value() if hasattr(value, "get_secret_value") else value


@pytest.mark.parametrize(
    "new,old,expected,deprecated",
    [
        ("new-test-token", None, "new-test-token", False),
        ("new-test-token", "old-test-token", "new-test-token", False),
        ("", "old-test-token", "", False),
        (None, "old-test-token", "old-test-token", True),
        (None, None, "", False),
    ],
)
def test_internal_service_token_env(monkeypatch, caplog, new, old, expected, deprecated):
    for name, value in [("INTERNAL_SERVICE_TOKEN", new), ("INTERNAL_TOKEN", old)]:
        monkeypatch.delenv(name, raising=False)
        if value is not None:
            monkeypatch.setenv(name, value)
    with caplog.at_level(logging.WARNING):
        settings = Settings(_env_file=None)
    assert token(settings) == expected
    assert ("INTERNAL_TOKEN is deprecated" in caplog.text) is deprecated
    assert "old-test-token" not in caplog.text
    assert "new-test-token" not in caplog.text
