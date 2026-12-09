"""Измерить неоднозначность знаков матриц на синтетической выборке train."""

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from apps.training.case02.data import SyntheticDataset
from apps.training.case02.train import DEFAULT_DATA
from docs.case02_reference import POSITIONS, read_labels


def canonicalize(matrix):
    """Зафиксировать знак первого порта и цепи соседних резонаторов."""
    signs = np.ones(14)
    signs[0] = 1 if matrix[0, 12] >= 0 else -1
    for i in range(11):
        signs[i + 1] = signs[i] * (1 if matrix[i, i + 1] >= 0 else -1)
    return signs[:, None] * matrix * signs[None, :]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--limit', type=int, default=10000)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error('--limit должен быть положительным')
    dataset = SyntheticDataset(args.data, 'train', args.limit)
    edges = [(i, j) for i, j in POSITIONS if i != j]
    raw_signatures, canonical_signatures = Counter(), Counter()
    changed = 0
    for path in dataset.paths:
        matrix, _ = read_labels(dataset.root / path)
        normalized = canonicalize(matrix)
        raw_signatures[''.join('+' if matrix[i, j] > 0 else '-' if matrix[i, j] < 0 else '0'
                               for i, j in edges)] += 1
        canonical_signatures[''.join('+' if normalized[i, j] > 0 else '-' if normalized[i, j] < 0 else '0'
                                     for i, j in edges)] += 1
        changed += int(not np.array_equal(matrix, normalized))
    report = {'split': 'train', 'selection': 'первые записи манифеста', 'count': len(dataset),
              'edge_order': [f'M{i + 1}_{j + 1}' for i, j in edges],
              'raw_signature_counts': raw_signatures.most_common(),
              'canonical_signature_counts': canonical_signatures.most_common(),
              'changed_by_canonicalization': changed,
              'note': 'Нулевая связь не определяет знак; это исследование меток, а не обучение модели.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
