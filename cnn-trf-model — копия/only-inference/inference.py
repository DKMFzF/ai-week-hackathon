from pathlib import Path

import numpy as np
import skrf as rf
import torch
from scipy.optimize import least_squares

from model import FilterCNN, forward_s_torch

BASE_DIR = Path(__file__).resolve().parent

CHECKPOINT_PATH = BASE_DIR / "weights" / "model.pth"

EXPECTED_FREQUENCIES = 256

DEVICE = torch.device("cpu")

_MODEL = None
_Y_MEAN = None
_Y_STD = None


class InferenceError(Exception):
    def __init__(self, code, message):
        self.code = code
        self.message = message
        super().__init__(message)


def load_model():
    global _MODEL, _Y_MEAN, _Y_STD

    if _MODEL is not None:
        return _MODEL, _Y_MEAN, _Y_STD

    if not CHECKPOINT_PATH.exists():
        raise InferenceError(
            "MODEL_LOAD_ERROR",
            f"Не найден checkpoint: {CHECKPOINT_PATH}",
        )

    try:
        checkpoint = torch.load(
            CHECKPOINT_PATH,
            map_location=DEVICE,
            weights_only=False,
        )

        model = FilterCNN().to(DEVICE)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        y_mean = torch.as_tensor(
            checkpoint["y_mean"],
            dtype=torch.float32,
            device=DEVICE,
        ).reshape(1, 30)

        y_std = torch.as_tensor(
            checkpoint["y_std"],
            dtype=torch.float32,
            device=DEVICE,
        ).reshape(1, 30)

        if not torch.isfinite(y_mean).all():
            raise ValueError("Некорректные значения y_mean")

        if not torch.isfinite(y_std).all():
            raise ValueError("Некорректные значения y_std")

        if torch.any(y_std <= 0):
            raise ValueError("Значения y_std должны быть положительными")

        _MODEL = model
        _Y_MEAN = y_mean
        _Y_STD = y_std

        return _MODEL, _Y_MEAN, _Y_STD

    except InferenceError:
        raise

    except Exception as exc:
        raise InferenceError(
            "MODEL_LOAD_ERROR",
            f"Ошибка загрузки модели: {str(exc)}",
        )


def prepare_s2p_input(file_path):
    file_path = Path(file_path)

    if not file_path.exists():
        raise InferenceError(
            "INVALID_S2P_FILE",
            "Файл не найден",
        )

    if file_path.suffix.lower() != ".s2p":
        raise InferenceError(
            "INVALID_S2P_FILE",
            "Ожидался файл с расширением .s2p",
        )

    try:
        network = rf.Network(str(file_path))
        f_hz = np.asarray(network.f, dtype=np.float64)
        s = np.asarray(network.s)

    except Exception as exc:
        raise InferenceError(
            "INVALID_S2P_FILE",
            f"Не удалось прочитать S2P-файл: {str(exc)}",
        )

    if s.ndim != 3 or s.shape[1:] != (2, 2):
        raise InferenceError(
            "INVALID_S2P_FILE",
            "Файл должен содержать S-параметры двухпортового устройства",
        )

    if len(f_hz) != EXPECTED_FREQUENCIES:
        raise InferenceError(
            "INVALID_FREQUENCY_GRID",
            (
                f"Ожидалось {EXPECTED_FREQUENCIES} частотных точек, "
                f"получено {len(f_hz)}"
            ),
        )

    if not np.all(np.isfinite(f_hz)):
        raise InferenceError(
            "INVALID_FREQUENCY_GRID",
            "Частотная сетка содержит некорректные значения",
        )

    if np.any(f_hz <= 0) or np.any(np.diff(f_hz) <= 0):
        raise InferenceError(
            "INVALID_FREQUENCY_GRID",
            "Частоты должны быть положительными и строго возрастающими",
        )

    if not np.all(np.isfinite(s)):
        raise InferenceError(
            "INVALID_S2P_FILE",
            "S-параметры содержат NaN или Inf",
        )

    x_np = np.stack(
        [
            s[:, 0, 0].real,
            s[:, 0, 0].imag,
            s[:, 1, 0].real,
            s[:, 1, 0].imag,
            s[:, 0, 1].real,
            s[:, 0, 1].imag,
            s[:, 1, 1].real,
            s[:, 1, 1].imag,
        ],
        axis=0,
    )

    x = torch.as_tensor(
        x_np,
        dtype=torch.float32,
        device=DEVICE,
    ).unsqueeze(0)

    f_hz = torch.as_tensor(
        f_hz,
        dtype=torch.float64,
        device=DEVICE,
    ).unsqueeze(0)

    return x, f_hz


def get_complex_s(x):
    s11 = torch.complex(x[:, 0], x[:, 1])
    s21 = torch.complex(x[:, 2], x[:, 3])
    s12 = torch.complex(x[:, 4], x[:, 5])
    s22 = torch.complex(x[:, 6], x[:, 7])

    return torch.stack(
        [
            torch.stack([s11, s12], dim=-1),
            torch.stack([s21, s22], dim=-1),
        ],
        dim=-2,
    )


def refine_single(
    prediction_norm,
    x,
    f_hz,
    y_mean,
    y_std,
    max_nfev=100,
    prior_weight=1e-4,
):
    z0 = prediction_norm.detach().cpu().numpy().astype(np.float64)

    y_mean = torch.as_tensor(
        y_mean,
        dtype=torch.float64,
        device=DEVICE,
    ).reshape(1, 30)

    y_std = torch.as_tensor(
        y_std,
        dtype=torch.float64,
        device=DEVICE,
    ).reshape(1, 30)

    with torch.no_grad():
        s_true = get_complex_s(x)

    s_true_selected = torch.stack(
        [
            s_true[..., 0, 0],
            s_true[..., 1, 0],
            s_true[..., 1, 1],
        ],
        dim=-1,
    )

    s_true_np = s_true_selected[0].detach().cpu().numpy()

    def residual(z):
        z_tensor = torch.as_tensor(
            z,
            dtype=torch.float64,
            device=DEVICE,
        ).reshape(1, 30)

        params_raw = z_tensor * y_std + y_mean

        with torch.no_grad():
            s_pred = forward_s_torch(f_hz, params_raw)
            s_pred_selected = torch.stack(
                [
                    s_pred[..., 0, 0],
                    s_pred[..., 1, 0],
                    s_pred[..., 1, 1],
                ],
                dim=-1,
            )

        s_pred_np = s_pred_selected[0].detach().cpu().numpy()
        diff = s_pred_np - s_true_np

        residual_s = np.concatenate([diff.real.ravel(), diff.imag.ravel()])
        residual_prior = np.sqrt(prior_weight) * (z - z0)

        return np.concatenate([residual_s, residual_prior])

    try:
        result = least_squares(
            fun=residual,
            x0=z0,
            method="trf",
            jac="2-point",
            x_scale="jac",
            max_nfev=max_nfev,
        )
    except Exception as exc:
        raise InferenceError(
            "OPTIMIZATION_ERROR",
            f"Ошибка численной оптимизации: {str(exc)}",
        )

    optimized_raw = (
        result.x * y_std.cpu().numpy().reshape(-1)
        + y_mean.cpu().numpy().reshape(-1)
    )

    if not np.all(np.isfinite(optimized_raw)):
        raise InferenceError(
            "NON_FINITE_RESULT",
            "Оптимизация вернула некорректные параметры",
        )

    return {
        "params": optimized_raw,
        "success": bool(result.success),
        "nfev": int(result.nfev),
        "initial_loss": float(np.sum(residual(z0) ** 2)),
        "final_loss": float(np.sum(residual(result.x) ** 2)),
        "message": str(result.message),
    }