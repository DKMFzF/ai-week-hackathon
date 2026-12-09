"""Сравнить CNN и её TRF-уточнение на синтетике или EM."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from apps.service.case02 import Extractor
from apps.service.refinement import refine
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
    parser.add_argument('--max-nfev', type=int, default=100)
    parser.add_argument('--margin', type=float, default=0.1)
    args = parser.parse_args()
    if args.limit < 1 or args.max_nfev < 1 or not np.isfinite(args.margin) or args.margin < 0:
        parser.error('Размер, бюджет и запас границ должны быть допустимыми')
    if (args.em_root is None) != (args.em_manifest is None):
        parser.error('--em-root и --em-manifest задаются вместе')
    params = json.loads(args.ranges.read_text(encoding='utf-8'))['parameters']
    expected_names = [f'M{i + 1}_{j + 1}' for i, j in POSITIONS] + ['log_Q']
    if [p['name'] for p in params] != expected_names:
        parser.error('Диапазоны должны следовать порядку POSITIONS и log_Q')
    lower = np.array([p['train_min'] for p in params])
    upper = np.array([p['train_max'] for p in params])
    span = upper - lower
    lower -= args.margin * span
    upper += args.margin * span
    torch.set_num_threads(1)
    extractor = Extractor(args.checkpoint)
    if args.em_manifest:
        paths = json.loads(args.em_manifest.read_text(encoding='utf-8'))[:args.limit]
        root = args.em_root
        split = 'em'
    else:
        dataset = SyntheticDataset(args.data, 'val', args.limit)
        paths = dataset.paths
        root = dataset.root
        split = 'val'
    if not paths:
        parser.error('Выборка пуста')
    samples, failures = [], []
    for path in paths:
        try:
            frequencies, s = read_s2p(root / path)
            start = time.perf_counter()
            baseline = extractor.extract(frequencies, s)
            cnn_seconds = time.perf_counter() - start
            updated = refine(frequencies, s, baseline['M'], baseline['Q'], lower, upper,
                             max_nfev=args.max_nfev)
            sample = {'path': path, 'cnn_rmse': baseline['complex_rmse'],
                      'refined_rmse': updated['complex_rmse'],
                      'cnn_seconds': cnn_seconds, 'refinement_seconds': updated['seconds'],
                      'forward_calls': updated['forward_calls'], 'optimizer_success': updated['success'],
                      'optimizer_status': updated['status'], 'optimizer_message': updated['message']}
            if split == 'val':
                true_m, true_q = read_labels(root / path)
                sample.update({'cnn_m_errors': matrix_group_errors(true_m, baseline['M']),
                               'refined_m_errors': matrix_group_errors(true_m, updated['M']),
                               'cnn_q_ape': abs(baseline['Q'] - true_q) / true_q,
                               'refined_q_ape': abs(updated['Q'] - true_q) / true_q})
            samples.append(sample)
        except (OSError, ValueError, np.linalg.LinAlgError, OverflowError) as exc:
            failures.append({'path': path, 'error': str(exc)})
    if not samples:
        raise RuntimeError('Не удалось обработать ни одного примера')
    report = {'checkpoint': str(args.checkpoint), 'ranges': str(args.ranges), 'margin': args.margin,
              'max_nfev': args.max_nfev, 'split': split, 'manifest': str(args.em_manifest) if args.em_manifest else None,
              'attempted': len(paths),
              'completed': len(samples), 'failures': failures, 'samples': samples,
              'note': 'Экспериментальные границы по train; success=false означает отсутствие сходимости.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items() if key != 'samples'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
