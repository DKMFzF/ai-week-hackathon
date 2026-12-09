"""Сопоставить эталонный прямой расчёт с размеченными синтетическими файлами."""

import argparse
import json
from pathlib import Path

import numpy as np

from apps.training.case02.data import SyntheticDataset
from apps.training.case02.train import DEFAULT_DATA
from docs.case02_reference import forward_s, read_labels, read_s2p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--split', choices=['train', 'val'], default='val')
    parser.add_argument('--limit', type=int, default=1000)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error('--limit должен быть положительным')
    dataset = SyntheticDataset(args.data, args.split, args.limit)
    samples, failures = [], []
    for path in dataset.paths:
        try:
            frequencies, observed = read_s2p(dataset.root / path)
            matrix, q = read_labels(dataset.root / path)
            predicted = forward_s(frequencies, matrix, q)
            if not np.isfinite(observed).all() or not np.isfinite(predicted).all():
                raise ValueError('Неконечные S-параметры')
            delta = predicted[:, [0, 1, 1], [0, 0, 1]] - observed[:, [0, 1, 1], [0, 0, 1]]
            samples.append({'path': path, 'complex_rmse': float(np.sqrt(np.mean(np.abs(delta) ** 2))),
                            'max_complex_error': float(np.max(np.abs(delta)))})
        except (OSError, ValueError, np.linalg.LinAlgError, OverflowError) as exc:
            failures.append({'path': path, 'error': str(exc)})
    if not samples:
        raise RuntimeError('Не удалось обработать ни одного примера')
    result = {'split': args.split, 'selection': 'первые записи манифеста',
              'attempted': len(dataset), 'succeeded': len(samples), 'failures': failures,
              'median_complex_rmse': float(np.median([s['complex_rmse'] for s in samples])),
              'maximum_complex_error': max(s['max_complex_error'] for s in samples),
              'worst': max(samples, key=lambda s: s['max_complex_error']),
              'samples': samples,
              'note': ('Эталонные M и Q использованы только для аудита прямой модели. '
                       'Результат не оценивает качество извлечения нейросетью.')}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in result.items() if key != 'samples'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
