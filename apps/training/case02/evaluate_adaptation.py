"""Сравнить CNN и локальную адаптацию на synthetic val или EM."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from apps.service.case02 import Extractor
from apps.service.local_adaptation import adapt
from apps.training.case02.data import SyntheticDataset
from apps.training.case02.train import DEFAULT_DATA
from docs.case02_reference import POSITIONS, matrix_group_errors, read_labels, read_s2p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--checkpoint', type=Path, default=Path('artifacts/case02/cnn.pt'))
    parser.add_argument('--ranges', type=Path, required=True)
    parser.add_argument('--em-root', type=Path)
    parser.add_argument('--em-manifest', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=10)
    parser.add_argument('--margin', type=float, default=0.1)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.limit < 1 or not np.isfinite(args.margin) or args.margin < 0:
        parser.error('Размер выборки и запас границ должны быть допустимыми')
    if (args.em_root is None) != (args.em_manifest is None):
        parser.error('--em-root и --em-manifest задаются вместе')
    params = json.loads(args.ranges.read_text(encoding='utf-8'))['parameters']
    names = [f'M{i + 1}_{j + 1}' for i, j in POSITIONS] + ['log_Q']
    if [p['name'] for p in params] != names:
        parser.error('Диапазоны должны следовать порядку POSITIONS и log_Q')
    lower = np.array([p['train_min'] for p in params])
    upper = np.array([p['train_max'] for p in params])
    margin = args.margin * (upper - lower)
    lower -= margin
    upper += margin
    if args.em_manifest:
        paths = json.loads(args.em_manifest.read_text(encoding='utf-8'))[:args.limit]
        root, split = args.em_root, 'em'
    else:
        dataset = SyntheticDataset(args.data, 'val', args.limit)
        paths, root, split = dataset.paths, dataset.root, 'val'
    if not paths:
        parser.error('Выборка пуста')
    torch.set_num_threads(1)
    extractor = Extractor(args.checkpoint)
    samples, failures = [], []
    for index, path in enumerate(paths):
        try:
            frequencies, observed = read_s2p(root / path)
            start = time.perf_counter()
            baseline = extractor.extract(frequencies, observed)
            cnn_seconds = time.perf_counter() - start
            start = time.perf_counter()
            updated = adapt(extractor, frequencies, observed, lower, upper, seed=args.seed + index)
            adaptation_seconds = time.perf_counter() - start
            adapted = updated['result']
            sample = {'path': path, 'cnn_rmse': baseline['complex_rmse'],
                      'adapted_rmse': adapted['complex_rmse'], 'cnn_seconds': cnn_seconds,
                      'adaptation_seconds': adaptation_seconds, 'history': updated['history']}
            if split == 'val':
                reference_m, reference_q = read_labels(root / path)
                sample.update({'cnn_m_errors': matrix_group_errors(reference_m, baseline['M']),
                               'adapted_m_errors': matrix_group_errors(reference_m, adapted['M']),
                               'cnn_q_ape': abs(baseline['Q'] - reference_q) / reference_q,
                               'adapted_q_ape': abs(adapted['Q'] - reference_q) / reference_q})
            samples.append(sample)
        except (OSError, ValueError, np.linalg.LinAlgError, OverflowError) as exc:
            failures.append({'path': path, 'error': str(exc)})
    if not samples:
        raise RuntimeError('Не удалось обработать ни одного примера')
    report = {'checkpoint': str(args.checkpoint), 'ranges': str(args.ranges), 'margin': args.margin,
              'split': split, 'manifest': str(args.em_manifest) if args.em_manifest else None,
              'selection': 'первые записи манифеста', 'seed': args.seed, 'attempted': len(paths),
              'completed': len(samples), 'failures': failures, 'samples': samples,
              'note': 'Экспериментальные диапазоны train; метки EM отсутствуют.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items() if key != 'samples'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
