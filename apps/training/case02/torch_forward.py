"""Дифференцируемый прямой расчёт кейса 02 для батча параметров."""

import torch

from docs.case02_reference import BW_HZ, ETA_A, ETA_B, F0_HZ, PHASE_A, PHASE_B, POSITIONS


def forward_s_torch(frequencies_hz, parameters):
    """Параметры формы (B, 30): 29 элементов POSITIONS и log(Q)."""
    if parameters.ndim != 2 or parameters.shape[1] != 30:
        raise ValueError('Ожидаются параметры формы (B, 30)')
    if frequencies_hz.ndim != 1 or frequencies_hz.numel() < 1:
        raise ValueError('Ожидается непустая одномерная сетка частот')
    dtype, device = parameters.dtype, parameters.device
    if dtype not in (torch.float32, torch.float64):
        raise ValueError('Параметры должны быть float32 или float64')
    frequency = frequencies_hz.to(device=device, dtype=dtype)
    basis = torch.zeros((29, 14, 14), dtype=dtype, device=device)
    for k, (i, j) in enumerate(POSITIONS):
        basis[k, i, j] = 1
        basis[k, j, i] = 1
    matrix = torch.einsum('bk,kij->bij', parameters[:, :29], basis)
    q = parameters[:, 29].exp()
    fbw = BW_HZ / F0_HZ
    omega = (frequency / F0_HZ - F0_HZ / frequency) / fbw
    u = torch.diag(torch.tensor([1.0] * 12 + [0.0, 0.0], dtype=dtype, device=device))
    r = torch.diag(torch.tensor([0.0] * 12 + [1.0, 1.0], dtype=dtype, device=device))
    a = (r[None, None] + u[None, None] / (q[:, None, None, None] * fbw)
         + 1j * (omega[None, :, None, None] * u[None, None] - matrix[:, None]))
    rhs = torch.eye(14, dtype=a.dtype, device=device)[:, 12:]
    b = torch.linalg.solve(a, rhs)[..., 12:, :]
    diagonal = torch.diagonal(b, dim1=-2, dim2=-1)
    response = 2 * b + torch.diag_embed(1 - 4 * diagonal)
    d = torch.exp(-((ETA_A * omega + ETA_B) + 1j * (PHASE_A * omega + PHASE_B)))
    return response * d[None, :, None, None] ** 2
