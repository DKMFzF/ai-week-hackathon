import numpy as np
import torch
import torch.nn as nn

# Порядок 29 независимых элементов матрицы M.
# Индексы узлов начинаются с нуля:
# 0–11 — резонаторы, 12 — входной порт, 13 — выходной порт.

POSITIONS = (
    [(i, i) for i in range(12)]
    + [(i, i + 1) for i in range(11)]
    + [
        (1, 10),
        (2, 9),
        (3, 8),
        (4, 7),
    ]
    + [
        (0, 12),
        (11, 13),
    ]
)


class FilterCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.feature_extractor = nn.Sequential(
            nn.Conv1d(8, 32, kernel_size=7),
            nn.SiLU(),
            nn.AvgPool1d(3, stride=3),

            nn.Conv1d(32, 64, kernel_size=5),
            nn.SiLU(),

            nn.Conv1d(64, 64, kernel_size=5),
            nn.SiLU(),
            nn.MaxPool1d(2, stride=2),

            nn.Conv1d(64, 128, kernel_size=5),
            nn.MaxPool1d(2, stride=2),

            nn.Conv1d(128, 128, kernel_size=5),
        )

        self.regression_head = nn.Sequential(
            nn.Flatten(),

            nn.Linear(128 * 12, 512),
            nn.SiLU(),

            nn.Linear(512, 512),
            nn.SiLU(),

            nn.Linear(512, 30),
        )

    def forward(self, x):
        x = self.feature_extractor(x)
        return self.regression_head(x)


def decode_parameters(params):
    """
    Преобразует 30 параметров в матрицу M и Q.

    params:
        (30,) или (B, 30)

    returns:
        M: (14, 14) или (B, 14, 14)
        Q: float или (B,)
    """

    params = np.asarray(params, dtype=np.float64)

    if params.ndim == 1:
        params = params[None, :]

    if params.shape[1] != 30:
        raise ValueError(
            f"Ожидалось 30 параметров, получено {params.shape[1]}"
        )

    batch_size = params.shape[0]

    M = np.zeros(
        (batch_size, 14, 14),
        dtype=np.float64
    )

    for k, (i, j) in enumerate(POSITIONS):
        M[:, i, j] = params[:, k]
        M[:, j, i] = params[:, k]

    Q = np.exp(params[:, 29])

    if batch_size == 1:
        return M[0], float(Q[0])

    return M, Q


def forward_s_torch(f_hz, params):
    """
    f_hz:
        (B, F), частоты в Гц.

    params:
        (B, 30), 29 элементов M + log(Q).

    returns:
        S: (B, F, 2, 2)
    """

    batch_size, num_freq = f_hz.shape

    dtype = params.dtype
    device = params.device

    M = torch.zeros(
        batch_size,
        14,
        14,
        dtype=dtype,
        device=device
    )

    for idx, (i, j) in enumerate(POSITIONS):
        M[:, i, j] = params[:, idx]
        M[:, j, i] = params[:, idx]

    Q = torch.exp(params[:, 29])

    f0 = 12.73e9
    bw = 41e6
    fbw = bw / f0

    omega = (
        (f_hz / f0 - f0 / f_hz) / fbw
    ).to(dtype)

    U = torch.diag(
        torch.tensor(
            [1.0] * 12 + [0.0, 0.0],
            dtype=dtype,
            device=device
        )
    )

    R = torch.diag(
        torch.tensor(
            [0.0] * 12 + [1.0, 1.0],
            dtype=dtype,
            device=device
        )
    )

    A = (
        R
        + U / (Q[:, None, None, None] * fbw)
        + 1j * (
            omega[:, :, None, None] * U
            - M[:, None, :, :]
        )
    )

    rhs = torch.eye(
        14,
        dtype=A.dtype,
        device=device
    )[:, 12:]

    rhs = rhs.expand(
        batch_size,
        num_freq,
        14,
        2
    )

    Bp = torch.linalg.solve(
        A,
        rhs
    )[:, :, 12:, :]

    s11 = 1 - 2 * Bp[..., 0, 0]
    s21 = 2 * Bp[..., 1, 0]

    s12 = 2 * Bp[..., 0, 1]
    s22 = 1 - 2 * Bp[..., 1, 1]

    S = torch.stack(
        [
            torch.stack(
                [s11, s12],
                dim=-1
            ),
            torch.stack(
                [s21, s22],
                dim=-1
            ),
        ],
        dim=-2
    )

    phi = 0.0165 * omega + 0.545
    eta = -0.00015 * omega + 0.0026

    d = torch.exp(-eta - 1j * phi)

    return S * d[..., None, None] ** 2