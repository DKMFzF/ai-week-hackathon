"""Проверки разбора пути к CA-сертификату Valkey."""

from app.clients.valkey import BACKEND_ROOT, resolve_ca_cert_file


def test_relative_ca_cert_resolves_from_backend_root() -> None:
    resolved = resolve_ca_cert_file("certs/YandexInternalRootCA.crt")

    assert resolved == str(BACKEND_ROOT / "certs/YandexInternalRootCA.crt")


def test_absolute_ca_cert_is_kept() -> None:
    assert resolve_ca_cert_file("/tmp/ca.pem") == "/tmp/ca.pem"


def test_missing_ca_cert_stays_none() -> None:
    assert resolve_ca_cert_file(None) is None
