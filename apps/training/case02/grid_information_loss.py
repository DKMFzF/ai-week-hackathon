"""Измерить потери при переводе EM-отклика на сетку CNN и обратно."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from docs.case02_reference import read_s2p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--grid-points', type=int, help='Экспериментальная равномерная сетка с теми же краями')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=1000)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error('--limit должен быть положительным')
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    grid = np.asarray(checkpoint['frequencies_hz'], dtype=float)
    if grid.ndim != 1 or len(grid) < 2 or not np.isfinite(grid).all() or np.any(np.diff(grid) <= 0):
        raise ValueError('Некорректная сетка CNN')
    if args.grid_points is not None:
        if args.grid_points < 2:
            parser.error('--grid-points должен быть не меньше двух')
        grid = np.linspace(grid[0], grid[-1], args.grid_points)
    paths = json.loads(args.manifest.read_text(encoding='utf-8'))[:args.limit]
    if not paths:
        parser.error('Манифест пуст')
    samples, failures = [], []
    for path in paths:
        try:
            frequencies, s = read_s2p(args.directory / path)
            if (not np.isfinite(frequencies).all() or not np.isfinite(s).all()
                    or np.any(np.diff(frequencies) <= 0) or frequencies[0] > grid[0]
                    or frequencies[-1] < grid[-1]):
                raise ValueError('Некорректный диапазон или нечисловые данные')
            mask = (frequencies >= grid[0]) & (frequencies <= grid[-1])
            channel = mask & (frequencies >= 12.712e9) & (frequencies <= 12.748e9)
            if not channel.any():
                raise ValueError('Нет точек в полосе канала')
            selected = s[:, [0, 1, 1], [0, 0, 1]]
            restored = np.empty((int(mask.sum()), 3), dtype=complex)
            for i in range(3):
                x = selected[:, i]
                reduced = np.interp(grid, frequencies, x.real) + 1j * np.interp(grid, frequencies, x.imag)
                restored[:, i] = (np.interp(frequencies[mask], grid, reduced.real)
                                  + 1j * np.interp(frequencies[mask], grid, reduced.imag))
            error = restored - selected[mask]
            sample = {'path': path, 'full_rmse': float(np.sqrt(np.mean(np.abs(error) ** 2))),
                      'channel_rmse': float(np.sqrt(np.mean(np.abs(error[channel[mask]]) ** 2))),
                      'channel_s21_rmse': float(np.sqrt(np.mean(np.abs(error[channel[mask], 1]) ** 2)))}
            samples.append(sample)
        except (OSError, ValueError, IndexError) as exc:
            failures.append({'path': path, 'error': str(exc)})
    if not samples:
        raise RuntimeError('Не удалось обработать ни одного примера')
    percentiles = {metric: {str(p): float(np.percentile([s[metric] for s in samples], p))
                            for p in (50, 90, 95)}
                   for metric in ('full_rmse', 'channel_rmse', 'channel_s21_rmse')}
    report = {'manifest': str(args.manifest), 'selection': 'первые записи манифеста',
              'attempted': len(paths), 'succeeded': len(samples), 'failures': failures,
              'manifest_sha256': hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
              'checkpoint': str(args.checkpoint), 'checkpoint_sha256': hashlib.sha256(args.checkpoint.read_bytes()).hexdigest(),
              'grid_source': 'checkpoint' if args.grid_points is None else 'равномерная экспериментальная сетка',
              'frequency_grid_count': len(grid), 'frequency_grid_hz': [float(grid[0]), float(grid[-1])],
              'channel_hz': [12.712e9, 12.748e9], 'percentiles': percentiles, 'samples': samples,
              'note': ('Оценена только линейная интерполяция комплексных значений, не точность CNN. '
                       'Точки вне диапазона сетки CNN исключены, экстраполяция не выполняется.')}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items() if key != 'samples'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
