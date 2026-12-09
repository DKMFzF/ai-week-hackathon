"""Проверить частотные сетки синтетических файлов по метаданным набора."""

import argparse
import json
from pathlib import Path

import numpy as np

from apps.training.case02.data import SyntheticDataset
from apps.training.case02.train import DEFAULT_DATA
from docs.case02_reference import read_s2p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--split', choices=['train', 'val'], required=True)
    parser.add_argument('--limit', type=int, default=1000)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error('--limit должен быть положительным')
    info = json.loads((args.data / 'dataset_info.json').read_text(encoding='utf-8'))
    grid = np.asarray(info['frequencies_hz'], dtype=float)
    dataset = SyntheticDataset(args.data, args.split, args.limit)
    failures = []
    for path in dataset.paths:
        try:
            frequencies, s = read_s2p(dataset.root / path)
            if frequencies.shape != grid.shape or not np.allclose(frequencies, grid, rtol=0, atol=1e-3):
                raise ValueError('Частотная сетка отличается от dataset_info.json')
            if not np.isfinite(s).all():
                raise ValueError('В S присутствуют NaN или Inf')
        except (OSError, ValueError) as exc:
            failures.append({'path': path, 'error': str(exc)})
    report = {'split': args.split, 'selection': 'первые записи манифеста',
              'attempted': len(dataset), 'succeeded': len(dataset) - len(failures),
              'tolerance_hz': 1e-3, 'failures': failures,
              'dataset_fingerprint': info['source_dataset_fingerprint']}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
