"""Проверки выбора метода и адаптера ML-контракта."""

import sys
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.analysis.ml import ROOT, analyze_ml, methods
from app.analysis.s2p import S2PData, parse_s2p
from app.analysis.static import StaticResult, analyze
from app.core.config import Settings


def test_ensemble_and_quantum_require_their_extra_artifacts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("app.analysis.ml.importlib.util.find_spec", lambda name: object())
    checkpoint = tmp_path / "cnn_seed0.npz"
    checkpoint.write_bytes(b"placeholder")
    entries = {item["id"]: item for item in methods(Settings(
        _env_file=None, ml_jax_checkpoint=str(checkpoint)
    ))}
    assert not entries["jax_m3"]["available"]
    assert "cnn_seed1.npz" in entries["jax_m3"]["reason"]
    assert not entries["jax_q"]["available"]
    assert "q_heads.npz" in entries["jax_q"]["reason"]


def test_method_catalog_includes_static_and_reports_unconfigured(client: TestClient) -> None:
    response = client.get("/api/v1/ml/methods")
    assert response.status_code == 200
    entries = {item["id"]: item for item in response.json()}
    assert entries["static-m12-v1"]["available"] is True
    assert entries["jax_m2"]["available"] is False
    assert entries["jax_m2"]["reason"]
    assert entries["cnn_trf_upload"]["available"] is False
    assert entries["cnn_trf_upload"]["reason"]


def test_cnn_trf_upload_requires_only_checkpoint(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("app.analysis.ml.importlib.util.find_spec", lambda name: object())
    checkpoint = tmp_path / "cnn_trf.pth"
    checkpoint.write_bytes(b"placeholder")
    entries = {
        item["id"]: item
        for item in methods(Settings(_env_file=None, ml_checkpoint=str(checkpoint)))
    }
    assert entries["cnn_trf_upload"]["available"] is True
    assert entries["cnn_trf_upload"]["reason"] is None


def test_model_comparison_only_requires_a_single_s2p(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.api.routes import ml

    def compare(data):
        assert data.n_points == 256
        return [
            {"id": method, "title": title, "status": "ok"}
            for method, title, _ in ml.COMPARISON
        ]

    monkeypatch.setattr(ml, "_compare", compare)
    frequencies = np.linspace(*ml.CASE_GRID_HZ, 256)
    touchstone = "# Hz S RI R 50\n" + "\n".join(f"{f} 0 0 0 0 0 0 0 0" for f in frequencies)
    response = client.post(
        "/api/v1/ml/compare", files={"file": ("filter.s2p", touchstone.encode())}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["n_points"] == 256
    assert [model["title"] for model in data["models"]] == ["M4s", "M2", "CNN-TRF", "Q", "Qc"]


def test_model_comparison_rejects_invalid_touchstone(client: TestClient) -> None:
    response = client.post("/api/v1/ml/compare", files={"file": ("broken.s2p", b"broken")})
    assert response.status_code == 422
    assert response.json()["error"]["message"]


def test_unknown_method_rejected_before_version_created(client: TestClient) -> None:
    obj = client.post("/api/v1/objects", json={"name": "x", "f0_hz": 12.73e9, "bw_hz": 41e6}).json()
    response = client.post(
        f"/api/v1/objects/{obj['id']}/versions",
        data={"source": "synthetic", "change_note": "test", "method": "missing"},
        files={"file": ("x.s2p", b"anything")},
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_method"
    assert client.get(f"/api/v1/objects/{obj['id']}").json()["versions"] == []


def test_selected_method_is_saved_and_unknown_preserved(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.api.routes import versions

    def fake_analyze(data, record, source, method, settings):
        result = analyze(data, f0_hz=record["f0_hz"], bw_hz=record["bw_hz"], perturbations=0)
        result.payload.update(model=method, trust="unknown", trust_reason="нет калибровки")
        return StaticResult(result.payload, "unknown", "нет калибровки")

    monkeypatch.setattr(versions, "analyze_ml", fake_analyze)
    monkeypatch.setattr(versions, "methods", lambda settings: [{"id": "jax_m2", "available": True}])
    obj = client.post("/api/v1/objects", json={"name": "x", "f0_hz": 12.73e9, "bw_hz": 36e6}).json()
    sample = Path(__file__).parent / "fixtures" / "ku-12-channel-3.s2p"
    with sample.open("rb") as file:
        response = client.post(
            f"/api/v1/objects/{obj['id']}/versions",
            data={"source": "synthetic", "change_note": "test", "method": "jax_m2"},
            files={"file": (sample.name, file)},
        )
    assert response.status_code == 201
    assert response.json()["run"]["model"] == "jax_m2"
    assert response.json()["run"]["trust"] == "unknown"
    assert response.json()["analysis"]["trust"] == "unknown"


def test_adapter_preserves_unknown_and_response(monkeypatch: pytest.MonkeyPatch) -> None:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    plugin = pytest.importorskip("modules.extract_mq.module")
    frequencies = np.array([12.7e9, 12.75e9])
    s = np.zeros((2, 2, 2), dtype=complex)
    data = S2PData(frequencies, s, 2, 2, "HZ", "RI")
    matrix = np.zeros((14, 14)).tolist()
    serialized = {"real": s.real.tolist(), "imag": s.imag.tolist()}
    result = {
        "status": "ok",
        "coupling_matrix": {"M": matrix, "Q": 6000.0},
        "s_params": {"reconstructed": serialized},
        "checks": [
            {
                "kind": kind,
                "status": "unknown",
                "value": None,
                "threshold": None,
                "details": {"reason": "не откалибровано"},
            }
            for kind in ("conditions", "ranges", "reconstruction", "stability")
        ],
        "trust": {"status": "unknown", "reason": "не откалибровано"},
        "metrics": {"complex_rmse": 0.0},
    }
    monkeypatch.setattr(plugin, "run", lambda **kwargs: result)
    record = {
        "n_resonators": 12,
        "f0_hz": 12.73e9,
        "bw_hz": 41e6,
        "topology": [[i, i + 1] for i in range(1, 12)] + [[2, 11], [3, 10], [4, 9], [5, 8]],
    }
    output = analyze_ml(data, record, "synthetic", "jax_m0", Settings())
    assert output.trust == "unknown"
    assert output.payload["ml_result"] is result
    assert output.payload["matrix"]["q"] == 6000.0
    record["bw_hz"] = 36e6
    with pytest.raises(ValueError, match="паспорту"):
        analyze_ml(data, record, "synthetic", "jax_m0", Settings())


class _StubInference:
    """Заглушка инференса: до весов доходит только пройденная проверка условий."""

    def __init__(self, **options: object) -> None:
        self.options = options

    def infer_arrays(self, frequencies, s, *, method: str = "cnn") -> dict:
        return {
            "status": "error",
            "method": {"name": method, "version": None},
            "error": {"code": "method_failed", "message": "веса в тесте не заданы"},
        }


def _load_plugin():
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    return pytest.importorskip("modules.extract_mq.module")


def test_plugin_conditions_accept_sweep_wider_than_passport_band(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    plugin = _load_plugin()
    monkeypatch.setattr(plugin, "InferenceService", _StubInference)
    data = parse_s2p((Path(__file__).parent / "fixtures" / "ku-12-channel-3.s2p").read_bytes())
    passport = plugin.load_passport()
    result = plugin.run(
        inputs={
            "s_params": {"f_hz": data.frequencies_hz, "s": data.s},
            "topology_id": passport["topology"]["id"],
            "source": "cst",
        },
        config={"method": "jax_m2"},
        passport=passport,
    )
    assert data.frequencies_hz[0] < passport["band_hz"][0]
    assert data.frequencies_hz[-1] > passport["band_hz"][1]
    conditions = result["checks"][0]
    assert conditions["kind"] == "conditions"
    assert conditions["status"] == "pass"
    assert result["error"]["code"] == "method_failed"


def test_plugin_conditions_reject_sweep_narrower_than_passport_band() -> None:
    plugin = _load_plugin()
    passport = plugin.load_passport()
    grid = np.linspace(12.70e9, 12.76e9, 101)
    result = plugin.run(
        inputs={
            "s_params": {"f_hz": grid, "s": np.zeros((grid.size, 2, 2), dtype=complex)},
            "topology_id": passport["topology"]["id"],
            "source": "cst",
        },
        config={"method": "jax_m2"},
        passport=passport,
    )
    conditions = result["checks"][0]
    assert conditions["status"] == "fail"
    assert conditions["details"]["reason"] == "Частотная сетка не покрывает полосу паспорта"
    assert result["status"] == "error"
    assert result["error"]["code"] == "incompatible_model"
