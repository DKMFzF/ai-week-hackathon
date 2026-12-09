"""Сверить дифференцируемую модель с эталоном и численными производными."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from apps.training.case02.torch_forward import forward_s_torch
from docs.case02_reference import POSITIONS, forward_s, read_labels, read_s2p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', type=Path, help='Синтетический файл с эталонными M и Q')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    frequency, observed = read_s2p(args.file)
    matrix, q = read_labels(args.file)
    values = np.array([matrix[i, j] for i, j in POSITIONS] + [np.log(q)])
    parameters = torch.tensor(values[None, :], dtype=torch.float64, requires_grad=True)
    frequencies = torch.tensor(frequency, dtype=torch.float64)
    target = torch.tensor(observed, dtype=torch.complex128)
    prediction = forward_s_torch(frequencies, parameters)[0]
    reference = forward_s(frequency, matrix, q)
    loss = torch.mean(torch.abs(prediction - target) ** 2)
    gradient = torch.autograd.grad(loss, parameters)[0].detach().numpy()[0]

    def reference_loss(params):
        candidate = np.zeros((14, 14), dtype=float)
        for (i, j), value in zip(POSITIONS, params[:29]):
            candidate[i, j] = candidate[j, i] = value
        delta = forward_s(frequency, candidate, float(np.exp(params[29]))) - observed
        return float(np.mean(np.abs(delta) ** 2))

    step = 1e-6
    numerical = []
    for i in range(30):
        offset = np.zeros(30)
        offset[i] = step
        numerical.append((reference_loss(values + offset) - reference_loss(values - offset)) / (2 * step))
    numerical = np.asarray(numerical)
    report = {'file': str(args.file), 'dtype': 'float64/complex128', 'frequency_points': len(frequency),
              'max_complex_difference': float(np.max(np.abs(prediction.detach().numpy() - reference))),
              'loss': float(loss.detach()), 'finite_difference_step': step,
              'max_gradient_absolute_difference': float(np.max(np.abs(gradient - numerical))),
              'gradient_l2_difference': float(np.linalg.norm(gradient - numerical)),
              'note': 'Один синтетический пример, CPU; проверка не доказывает корректность на всех входах.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
