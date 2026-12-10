"""Файловое хранилище платформы: .s2p и JSON результатов в Object Storage."""

from __future__ import annotations

import json
import logging
from typing import TYPE_CHECKING, Any, Protocol

import boto3
from botocore.config import Config
from botocore.exceptions import BotoCoreError, ClientError

from app.storage.base import StoreError

if TYPE_CHECKING:
    from app.core.config import Settings

logger = logging.getLogger(__name__)


class FileStorage(Protocol):
    """Операции с файлами версий и результатов расчёта."""

    def put_s2p(self, object_id: str, version_id: str, content: bytes) -> str: ...

    def read_s2p(self, path: str | None) -> bytes: ...

    def put_analysis(self, run_id: str, payload: dict[str, Any]) -> str: ...

    def read_analysis(self, path: str | None) -> dict[str, Any] | None: ...


class S3FileStorage:
    """S3-совместимое хранилище Yandex Object Storage."""

    def __init__(
        self,
        *,
        bucket: str,
        endpoint: str,
        region: str,
        access_key: str,
        secret_key: str,
        prefix: str = "",
    ) -> None:
        self._bucket = bucket
        self._prefix = prefix.strip("/")
        self._client = boto3.client(
            "s3",
            endpoint_url=endpoint,
            region_name=region,
            aws_access_key_id=access_key,
            aws_secret_access_key=secret_key,
            config=Config(
                signature_version="s3v4",
                s3={"addressing_style": "path"},
                retries={"max_attempts": 3},
            ),
        )

    @classmethod
    def from_settings(cls, settings: Settings) -> S3FileStorage:
        """Собрать хранилище из настроек или объяснить, чего не хватает."""
        if not settings.s3_configured:
            raise StoreError(
                "S3 не настроен: заполните CASE02_S3_BUCKET, "
                "CASE02_S3_ACCESS_KEY и CASE02_S3_SECRET_KEY"
            )
        return cls(
            bucket=settings.s3_bucket or "",
            endpoint=settings.s3_endpoint,
            region=settings.s3_region,
            access_key=settings.s3_access_key or "",
            secret_key=settings.s3_secret_key or "",
            prefix=settings.s3_prefix,
        )

    def _key(self, name: str) -> str:
        return f"{self._prefix}/{name}" if self._prefix else name

    def _put(self, key: str, body: bytes, content_type: str) -> None:
        try:
            self._client.put_object(
                Bucket=self._bucket,
                Key=key,
                Body=body,
                ContentType=content_type,
            )
        except (BotoCoreError, ClientError) as exc:
            raise StoreError(
                f"Не удалось записать s3://{self._bucket}/{key}: {exc}"
            ) from exc

    def put_s2p(self, object_id: str, version_id: str, content: bytes) -> str:
        """Сохранить файл версии и вернуть ключ объекта в бакете."""
        key = self._key(f"s2p/{object_id}/{version_id}.s2p")
        self._put(key, content, "application/octet-stream")
        return key

    def read_s2p(self, path: str | None) -> bytes:
        """Прочитать файл .s2p версии из бакета."""
        if not path:
            raise StoreError("У версии не сохранён путь к файлу .s2p")
        try:
            response = self._client.get_object(Bucket=self._bucket, Key=path)
            return response["Body"].read()
        except (BotoCoreError, ClientError) as exc:
            raise StoreError(
                f"Не удалось прочитать s3://{self._bucket}/{path}: {exc}"
            ) from exc

    def put_analysis(self, run_id: str, payload: dict[str, Any]) -> str:
        """Сохранить JSON расчёта и вернуть ключ объекта в бакете."""
        key = self._key(f"results/{run_id}.json")
        body = json.dumps(payload, ensure_ascii=False, allow_nan=False).encode("utf-8")
        self._put(key, body, "application/json")
        return key

    def read_analysis(self, path: str | None) -> dict[str, Any] | None:
        """Прочитать JSON расчёта; отсутствие файла — не ошибка, а пустой результат."""
        if not path:
            return None
        try:
            response = self._client.get_object(Bucket=self._bucket, Key=path)
            body = response["Body"].read()
        except ClientError as exc:
            code = exc.response.get("Error", {}).get("Code")
            if code in {"NoSuchKey", "404", "NotFound"}:
                logger.warning("Результат s3://%s/%s не найден", self._bucket, path)
                return None
            raise StoreError(
                f"Не удалось прочитать s3://{self._bucket}/{path}: {exc}"
            ) from exc
        except BotoCoreError as exc:
            raise StoreError(
                f"Не удалось прочитать s3://{self._bucket}/{path}: {exc}"
            ) from exc

        try:
            return json.loads(body)
        except ValueError:
            logger.warning("Некорректный JSON в s3://%s/%s", self._bucket, path)
            return None
