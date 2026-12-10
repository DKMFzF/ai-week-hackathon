"""Настройки сервиса, читаются из окружения с префиксом CASE02_."""

import re
from functools import lru_cache
from typing import Annotated, Literal

from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# Вне production разрешаем фронтенду работать на любом локальном порту
# (например, если `next dev` занял 3001 вместо 3000). Без этого браузер
# блокирует POST создания версии как cross-origin запрос.
LOCAL_ORIGIN_PATTERN = r"https?://(localhost|127\.0\.0\.1)(:\d+)?"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=(".env", ".env.local"), env_prefix="CASE02_", extra="ignore", populate_by_name=True
    )

    app_name: str = "Case 02 API"
    environment: Literal["local", "test", "production"] = "local"
    api_prefix: str = "/api/v1"
    cors_origins: Annotated[list[str], NoDecode] = [
        "http://localhost:3000",
        "http://127.0.0.1:3000",
    ]

    # Локальное хранилище платформы: индекс объектов, файлы .s2p и результаты.
    storage_dir: str = "storage"
    # Способ хранения: локальные JSON-файлы или YDB + Object Storage.
    storage_backend: Literal["local", "ydb"] = "local"
    s2p_max_bytes: int = 5 * 1024 * 1024
    analysis_perturbations: int = 2
    ml_checkpoint: str | None = None
    ml_jax_checkpoint: str | None = None
    ml_bounds_file: str | None = None
    llm_api_key: str | None = Field(
        default=None, validation_alias=AliasChoices("CASE02_LLM_API_KEY", "YC_API_KEY")
    )
    llm_model: str | None = Field(
        default=None, validation_alias=AliasChoices("CASE02_LLM_MODEL", "YC_MODEL")
    )
    llm_folder_id: str | None = Field(
        default=None, validation_alias=AliasChoices("CASE02_LLM_FOLDER_ID", "YC_FOLDER_ID")
    )
    llm_base_url: str = Field(
        default="https://llm.api.cloud.yandex.net/v1/chat/completions",
        validation_alias=AliasChoices("CASE02_LLM_BASE_URL", "YC_BASE_URL"),
    )
    llm_timeout_seconds: float = 60.0

    # Yandex Object Storage (S3 API): файлы версий и JSON результатов в режиме ydb.
    s3_endpoint: str = "https://storage.yandexcloud.net"
    s3_region: str = "ru-central1"
    s3_bucket: str | None = None
    s3_access_key: str | None = None
    s3_secret_key: str | None = None
    s3_prefix: str = ""

    # Yandex Managed Service for Valkey: подключение без TLS идёт на порт 6379.
    valkey_host: str | None = None
    valkey_port: int = 6379
    valkey_username: str | None = None
    valkey_password: str | None = None
    valkey_db: int = 0
    valkey_tls: bool = False
    valkey_ca_cert_file: str | None = None
    valkey_ssl_check_hostname: bool = True
    valkey_timeout_seconds: float = 5.0

    # Yandex Managed Service for YDB: grpcs-эндпоинт и путь базы внутри облака.
    ydb_endpoint: str | None = None
    ydb_database: str | None = None
    ydb_token: str | None = None
    # Автообновление IAM-токена: команда выпуска (например, `yc iam create-token`).
    # Используется локально, когда статический CASE02_YDB_TOKEN не задан.
    ydb_token_command: str | None = None
    ydb_token_command_timeout_seconds: float = 20.0
    ydb_connect_timeout_seconds: float = 5.0

    @field_validator("cors_origins", mode="before")
    @classmethod
    def split_origins(cls, value: object) -> object:
        """Разрешить перечисление источников через запятую в переменной окружения."""
        if isinstance(value, str):
            return [origin.strip() for origin in value.split(",") if origin.strip()]
        return value

    @field_validator(
        "valkey_host",
        "valkey_username",
        "valkey_password",
        "valkey_ca_cert_file",
        "ydb_endpoint",
        "ydb_database",
        "ydb_token",
        "ydb_token_command",
        "s3_bucket",
        "s3_access_key",
        "s3_secret_key",
        "llm_api_key",
        "llm_model",
        "llm_folder_id",
        mode="before",
    )
    @classmethod
    def empty_to_none(cls, value: object) -> object:
        """Пустое значение в окружении означает, что интеграция не настроена."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def valkey_configured(self) -> bool:
        """Настроено ли подключение к Valkey."""
        return self.valkey_host is not None

    @property
    def ydb_configured(self) -> bool:
        """Настроено ли подключение к YDB."""
        return self.ydb_endpoint is not None and self.ydb_database is not None

    @property
    def s3_configured(self) -> bool:
        """Настроено ли файловое хранилище в Object Storage."""
        return bool(self.s3_bucket and self.s3_access_key and self.s3_secret_key)

    @property
    def cors_origin_regex(self) -> str | None:
        """Вне production дополнительно разрешаем любой локальный порт разработки."""
        return None if self.environment == "production" else LOCAL_ORIGIN_PATTERN

    def is_allowed_origin(self, origin: str | None) -> bool:
        """Разрешён ли источник запроса для CORS и WebSocket агента."""
        if not origin:
            return True
        if origin in self.cors_origins:
            return True
        regex = self.cors_origin_regex
        return bool(regex and re.fullmatch(regex, origin))


@lru_cache
def get_settings() -> Settings:
    return Settings()
