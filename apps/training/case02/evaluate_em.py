"""Оценка отклика на файлах электродинамического набора без меток M и Q."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from apps.service.case02 import Extractor
from docs.case02_reference import read_s2p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='Корневой каталог с файлами .s2p')
    parser.add_argument('--manifest', type=Path, help='JSON-манифест путей относительно корневого каталога')
    parser.add_argument('--checkpoint', type=Path, default=Path('artifacts/case02/cnn.pt'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int)
    parser.add_argument('--plots', type=Path, help='Каталог графиков лучшего и худшего примера')
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit должен быть положительным')
    if args.manifest:
        entries = json.loads(args.manifest.read_text(encoding='utf-8'))
        paths = [args.directory / item for item in entries]
    else:
        paths = sorted(args.directory.rglob('*.s2p'))
    if args.limit is not None:
        paths = paths[:args.limit]
    if not paths:
        parser.error('Файлы .s2p не найдены')
    torch.set_num_threads(1)
    extractor = Extractor(args.checkpoint)
    failures = []
    count = 0
    sum_s = None
    sum_power = 0.0
    squared_error = 0.0
    magnitude_error = 0.0
    first_s = None
    constant = True
    reference_grid = None
    best = None
    worst = None
    samples = []
    for path in paths:
        try:
            frequencies, s = read_s2p(path)
            if reference_grid is not None and not np.array_equal(frequencies, reference_grid):
                raise ValueError('Частотная сетка отличается от остальных файлов')
            result = extractor.extract(frequencies, s)
            selected = s[:, [0, 1, 1], [0, 0, 1]]
            predicted = result['s_reconstructed'][:, [0, 1, 1], [0, 0, 1]]
            if not np.isfinite(selected).all() or not np.isfinite(predicted).all():
                raise ValueError('Неконечные значения S')
            reference_grid = frequencies
            if sum_s is None:
                sum_s = np.zeros_like(selected)
                first_s = selected.copy()
            constant = constant and np.array_equal(selected, first_s)
            sum_s += selected
            sum_power += float(np.sum(np.abs(selected) ** 2))
            squared_error += float(np.sum(np.abs(selected - predicted) ** 2))
            magnitude_error += float(np.sum(np.abs(np.abs(selected) - np.abs(predicted))))
            sample_error = float(np.sqrt(np.mean(np.abs(selected - predicted) ** 2)))
            sample = {'path': str(path), 'complex_rmse': sample_error,
                      'magnitude_mae': float(np.mean(np.abs(np.abs(selected) - np.abs(predicted)))),
                      'component_complex_rmse': {
                          name: float(np.sqrt(np.mean(np.abs(selected[:, i] - predicted[:, i]) ** 2)))
                          for i, name in enumerate(('S11', 'S21', 'S22'))}}
            samples.append(sample)
            if best is None or sample_error < best['complex_rmse']:
                best = sample
            if worst is None or sample_error > worst['complex_rmse']:
                worst = sample
            count += 1
        except (OSError, ValueError, np.linalg.LinAlgError, OverflowError) as exc:
            failures.append({'path': str(path), 'error': str(exc)})
    if not count:
        raise RuntimeError('Не удалось обработать ни одного примера')
    denominator = sum_power - float(np.sum(np.abs(sum_s) ** 2)) / count
    r2 = None if constant or denominator <= 0 else float(1 - squared_error / denominator)
    report = {'checkpoint': str(args.checkpoint), 'directory': str(args.directory),
              'manifest': str(args.manifest) if args.manifest else None,
              'attempted': len(paths), 'succeeded': count, 'failures': failures,
              'samples': samples,
              'complex_rmse_percentiles': {
                  str(p): float(np.percentile([sample['complex_rmse'] for sample in samples], p))
                  for p in (50, 90, 95)},
              'extremes_by_complex_rmse': {'best': best, 'worst': worst},
              'response_metrics': {'r2': r2, 'magnitude_mae': magnitude_error / (count * first_s.size)}}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    if args.plots:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        args.plots.mkdir(parents=True, exist_ok=True)
        for label, sample in [('best', best), ('worst', worst)]:
            frequencies, s = read_s2p(sample['path'])
            reconstructed = extractor.extract(frequencies, s)['s_reconstructed']
            fig, axes = plt.subplots(3, 2, figsize=(12, 9), sharex=True, constrained_layout=True)
            for row, (name, i, j) in enumerate([('S11', 0, 0), ('S21', 1, 0), ('S22', 1, 1)]):
                for column, component in enumerate(('real', 'imag')):
                    ax = axes[row, column]
                    ax.plot(frequencies / 1e9, getattr(s[:, i, j], component), label='Исходный')
                    ax.plot(frequencies / 1e9, getattr(reconstructed[:, i, j], component), label='Модель')
                    ax.set_ylabel(f'{component} {name}')
                    ax.grid(True)
                    ax.legend()
            for ax in axes[-1]:
                ax.set_xlabel('Частота, ГГц')
            fig.suptitle(f"{label}: complex RMSE = {sample['complex_rmse']:.5g}")
            fig.savefig(args.plots / f'{label}.png', dpi=150)
            plt.close(fig)
    print(json.dumps({key: value for key, value in report.items() if key != 'samples'},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
