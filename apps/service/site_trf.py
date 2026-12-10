"""Array adapter for the supplied CNN–TRF checkpoint and solver."""

from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicSpline
from scipy.optimize import least_squares

from apps.service.site_trf_model import FilterCNN, decode_parameters, forward_s_torch

START_HZ = 12_627_912_000.0
STOP_HZ = 12_832_914_000.0
GRID_HZ = np.linspace(START_HZ, STOP_HZ, 256)
CHANNELS = ([0, 1, 1], [0, 0, 1])


@lru_cache(maxsize=2)
def _load(checkpoint: Path, mtime_ns: int):
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model = FilterCNN()
    model.load_state_dict(weights["model_state_dict"])
    mean = torch.as_tensor(weights["y_mean"], dtype=torch.float32).reshape(30)
    std = torch.as_tensor(weights["y_std"], dtype=torch.float32).reshape(30)
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any():
        raise ValueError("Некорректная нормировка CNN-TRF")
    return model.eval(), mean, std


def extract(f, s, checkpoint):
    """The supplied solver fits on 256 points. The caller exports S on the original grid."""
    weights = Path(checkpoint).resolve()
    model, mean, std = _load(weights, weights.stat().st_mtime_ns)
    if f[0] > START_HZ + 1 or f[-1] < STOP_HZ - 1:
        raise ValueError("Частотная сетка не покрывает диапазон обучения CNN-TRF")
    if len(f) == len(GRID_HZ) and np.allclose(f, GRID_HZ, atol=1.0, rtol=0):
        grid, data = f, s
    else:
        grid = np.linspace(max(f[0], START_HZ), min(f[-1], STOP_HZ), len(GRID_HZ))
        data = CubicSpline(f, s, axis=0)(grid)

    channels = data[:, [0, 1, 0, 1], [0, 0, 1, 1]]
    x = np.stack((channels.real, channels.imag), axis=2).reshape(len(grid), 8).T
    measured = data[:, CHANNELS[0], CHANNELS[1]].astype(np.complex64)
    frequencies = torch.as_tensor(grid, dtype=torch.float64)[None]
    with torch.inference_mode():
        start = model(torch.as_tensor(x, dtype=torch.float32)[None])[0].numpy().astype(float)
    mean, std = mean.double(), std.double()

    def residual(z):
        params = torch.as_tensor(z, dtype=torch.float64) * std + mean
        with torch.inference_mode():
            model_s = forward_s_torch(frequencies, params[None])[0].numpy()
        delta = model_s[:, CHANNELS[0], CHANNELS[1]] - measured
        return np.concatenate((delta.real.ravel(), delta.imag.ravel(), 0.01 * (z - start)))

    result = least_squares(residual, start, method="trf", jac="2-point", x_scale="jac", max_nfev=100)
    matrix, q = decode_parameters(result.x * std.numpy() + mean.numpy())
    return matrix, q, {"trf_converged": bool(result.success), "evaluations": int(result.nfev)}
