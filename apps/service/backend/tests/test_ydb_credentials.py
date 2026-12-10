"""Проверки автообновляемых кредов YDB (команда выпуска IAM-токена)."""

import base64
import json
import shlex
import sys
import time

import pytest
import ydb
from ydb.iam import MetadataUrlCredentials

from app.clients.ydb import (
    DEFAULT_IAM_TOKEN_TTL_SECONDS,
    CommandTokenCredentials,
    build_credentials,
    token_ttl_seconds,
)
from app.core.config import Settings


def make_token(expires_in: float) -> str:
    """IAM-токен с заданным сроком жизни в формате ``t1.<payload>.<signature>``."""
    payload = json.dumps({"exp": time.time() + expires_in}).encode()
    encoded = base64.urlsafe_b64encode(payload).decode().rstrip("=")
    return f"t1.{encoded}.signature"


def test_token_ttl_is_taken_from_jwt_payload() -> None:
    ttl = token_ttl_seconds(make_token(600))

    assert 590 <= ttl <= 600


def test_token_ttl_falls_back_to_default_for_non_jwt() -> None:
    assert token_ttl_seconds("not-a-jwt") == DEFAULT_IAM_TOKEN_TTL_SECONDS


def test_command_credentials_issue_token() -> None:
    token = make_token(600)
    credentials = CommandTokenCredentials(
        shlex.join([sys.executable, "-c", f"print('{token}')"])
    )

    assert credentials.token == token
    assert credentials._is_token_valid()


def test_command_credentials_raise_on_failed_command() -> None:
    command = shlex.join([sys.executable, "-c", "import sys; sys.exit(2)"])
    credentials = CommandTokenCredentials(command)

    with pytest.raises(RuntimeError, match="вернула ошибку"):
        credentials._make_token_request()


def test_command_credentials_reject_empty_command() -> None:
    with pytest.raises(ValueError, match="Пустая команда"):
        CommandTokenCredentials("   ")


def test_build_credentials_prefers_static_token() -> None:
    settings = Settings(ydb_token="static-token", ydb_token_command="yc iam create-token")

    assert isinstance(build_credentials(settings), ydb.credentials.AuthTokenCredentials)


def test_build_credentials_uses_command_provider() -> None:
    settings = Settings(ydb_token=None, ydb_token_command="yc iam create-token")

    assert isinstance(build_credentials(settings), CommandTokenCredentials)


def test_environment_credentials_support_container_metadata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """В контейнере метаданные — основной способ: нужен пакет requests."""
    for name in (
        "YDB_SERVICE_ACCOUNT_KEY_FILE_CREDENTIALS",
        "YDB_USER",
        "YDB_ANONYMOUS_CREDENTIALS",
        "YDB_ACCESS_TOKEN_CREDENTIALS",
        "YDB_OAUTH2_KEY_FILE",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("YDB_METADATA_CREDENTIALS", "1")

    credentials = ydb.credentials_from_env_variables()

    assert isinstance(credentials, MetadataUrlCredentials)
