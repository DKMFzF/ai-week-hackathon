"""Оценка сохранённой модели на синтетической выборке с метками."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from apps.service.test.case02 import Extractor
from docs.case02_reference import parameter_metrics, read_labels, read_s2p, response_metrics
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
    failures = []
    for path in dataset.paths:
        try:
            full_path = dataset.root / path
            frequencies, s = read_s2p(full_path)
            matrix, q = read_labels(full_path)
            result = extractor.extract(frequencies, s)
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
              'parameter_metrics': parameter_metrics(matrices, predictions, qs, q_predictions),
              'response_metrics': response_metrics(responses, reconstructions)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
