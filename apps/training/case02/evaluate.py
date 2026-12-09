"""Оценка сохранённой модели на синтетической выборке с метками."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from apps.service.case02 import Extractor
from docs.case02_reference import matrix_group_errors, parameter_metrics, read_labels, read_s2p, response_metrics
from .data import SyntheticDataset
from .train import DEFAULT_DATA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=Path('artifacts/case02/cnn.pt'))
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--split', choices=['val', 'test'], default='test')
    parser.add_argument('--limit', type=int, default=None)
    parser.add_argument('--output', type=Path, default=Path('artifacts/case02/evaluation.json'))
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit должен быть положительным')
    torch.set_num_threads(1)
    dataset = SyntheticDataset(args.data, args.split, args.limit)
    extractor = Extractor(args.checkpoint)
    matrices, predictions, qs, q_predictions, responses, reconstructions = [], [], [], [], [], []
    failures, samples = [], []
    for path in dataset.paths:
        try:
            full_path = dataset.root / path
            frequencies, s = read_s2p(full_path)
            matrix, q = read_labels(full_path)
            result = extractor.extract(frequencies, s)
            observed = s[:, [0, 1, 1], [0, 0, 1]]
            predicted = result['s_reconstructed'][:, [0, 1, 1], [0, 0, 1]]
            samples.append({
                'path': path, 'complex_rmse': result['complex_rmse'],
                'component_complex_rmse': {
                    name: float(np.sqrt(np.mean(np.abs(observed[:, i] - predicted[:, i]) ** 2)))
                    for i, name in enumerate(('S11', 'S21', 'S22'))},
                'm_group_mae': matrix_group_errors(matrix, result['M']),
                'q_ape_percent': float(100 * abs(result['Q'] - q) / q),
            })
            matrices.append(matrix)
            predictions.append(result['M'])
            qs.append(q)
            q_predictions.append(result['Q'])
            responses.append(s)
            reconstructions.append(result['s_reconstructed'])
        except (OSError, ValueError, np.linalg.LinAlgError, OverflowError) as exc:
            failures.append({'path': path, 'error': str(exc)})
    if not matrices:
        raise RuntimeError('Не удалось обработать ни одного примера')
    result = {'checkpoint': str(args.checkpoint), 'split': args.split,
              'attempted': len(dataset), 'succeeded': len(matrices), 'failures': failures,
              'samples': samples,
              'complex_rmse_percentiles': {
                  str(p): float(np.percentile([sample['complex_rmse'] for sample in samples], p))
                  for p in (50, 90, 95)},
              'parameter_metrics': parameter_metrics(matrices, predictions, qs, q_predictions),
              'response_metrics': response_metrics(responses, reconstructions)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in result.items() if key != 'samples'},
                     indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
