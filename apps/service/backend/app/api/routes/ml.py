"""Каталог методов и сравнение по одному загруженному S2P."""

import logging
import sys
from pathlib import Path
from typing import Annotated

import numpy as np
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from app.analysis.ml import ROOT, methods
from app.analysis.s2p import S2PData, S2PError, parse_s2p, validate_s2p
from app.analysis.static import _chart
from app.core.config import Settings, get_settings

router = APIRouter(tags=["ml"])
logger = logging.getLogger(__name__)
WEIGHTS = ROOT / "modules" / "extract_mq" / "weights"
COMPARISON = (
    ("jax_m4s", "M4s", "cnn_seed0.npz"),
    ("jax_m2", "M2", "cnn_seed0.npz"),
    ("cnn_trf_upload", "CNN-TRF", "cnn_trf.pth"),
    ("jax_q", "Q", "cnn_seed0.npz"),
    ("jax_qc", "Qc", "cnn_seed0.npz"),
)
F0_HZ = 12.73e9
BW_HZ = 41e6
CASE_GRID_HZ = (12_627_912_000.0, 12_832_914_000.0)


@router.get("/ml/methods")
def list_methods(settings: Annotated[Settings, Depends(get_settings)]) -> list[dict]:
    return methods(settings)


def _compare(data: S2PData) -> list[dict]:
    if str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from apps.service.inference import InferenceService

    rows = []
    channel_i, channel_j = [0, 1, 1], [0, 0, 1]
    for method, title, weights in COMPARISON:
        result = InferenceService(checkpoint=WEIGHTS / weights).infer_arrays(
            data.frequencies_hz, data.s, method=method
        )
        row = {"id": method, "title": title, "status": result["status"]}
        if result["status"] != "ok":
            logger.warning("Comparison method %s failed: %s", method, result.get("error"))
            rows.append({**row, "message": "Расчёт этим методом не завершился."})
            continue
        values = result["result"]
        reconstructed = values["s_reconstructed"]
        predicted = np.asarray(reconstructed["real"]) + 1j * np.asarray(reconstructed["imag"])
        error = np.abs(predicted[:, channel_i, channel_j]) - np.abs(data.s[:, channel_i, channel_j])
        diagnostics = result["diagnostics"]
        rows.append({
            **row,
            "matrix": values["M"],
            "q": values["Q"],
            "mae_mag": float(np.mean(np.abs(error))),
            "complex_rmse": result["validation"]["response_rmse"],
            "seconds": diagnostics["duration_seconds"],
            "selected_branch": diagnostics["method"].get("selected"),
            "trf_converged": diagnostics["method"].get("trf_converged"),
            "chart": _chart(data, predicted, f0_hz=F0_HZ, bw_hz=BW_HZ),
            "s_reconstructed": reconstructed,
        })
    return rows


@router.post("/ml/compare")
async def compare_file(
    file: Annotated[UploadFile, File()], settings: Annotated[Settings, Depends(get_settings)]
) -> dict:
    filename = Path(file.filename or "").name
    if not filename.lower().endswith(".s2p"):
        raise HTTPException(422, "Выберите файл с расширением .s2p")
    content = await file.read(settings.s2p_max_bytes + 1)
    if len(content) > settings.s2p_max_bytes:
        raise HTTPException(413, "Файл превышает допустимый размер")
    try:
        data = parse_s2p(content)
        validate_s2p(data, f0_hz=F0_HZ, bw_hz=BW_HZ, max_points=4001)
    except S2PError as exc:
        raise HTTPException(422, str(exc)) from exc
    if not np.allclose(data.frequencies_hz[[0, -1]], CASE_GRID_HZ, atol=1.0, rtol=0):
        raise HTTPException(422, "Нужен диапазон кейса 12,627912–12,832914 ГГц")
    try:
        rows = await run_in_threadpool(_compare, data)
    except ImportError as exc:
        logger.warning("Comparison runtime is unavailable: %s", exc)
        raise HTTPException(503, "На сервере недоступны зависимости моделей") from exc
    return {
        "filename": filename,
        "n_points": data.n_points,
        "frequencies_hz": data.frequencies_hz.tolist(),
        "models": rows,
    }
