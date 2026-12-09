"""Измерение устойчивости M и Q к воспроизводимому комплексному шуму."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from apps.service.analysis import analyze
from apps.service.case02 import Extractor
from docs.case02_reference import read_s2p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--manifest', type=Path, required=True,
                        help='JSON-список путей относительно directory')
    parser.add_argument('--checkpoint', type=Path, default=Path('artifacts/case02/cnn.pt'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=100)
    parser.add_argument('--noise', type=float, default=1e-4)
    parser.add_argument('--perturbations', type=int, default=3)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error('--limit должен быть положительным')
    paths = json.loads(args.manifest.read_text(encoding='utf-8'))[:args.limit]
    if not paths:
        parser.error('Манифест пуст')
    torch.set_num_threads(1)
    extractor = Extractor(args.checkpoint)
    samples, failures = [], []
    for index, path in enumerate(paths):
        try:
            frequencies, s = read_s2p(args.directory / path)
            result = analyze(extractor, frequencies, s, topology='case02_12',
                             noise_level=args.noise, perturbations=args.perturbations,
                             seed=args.seed + index)
            stability = result['checks']['stability']
            samples.append({'path': path, 'complex_rmse': result['complex_rmse'],
                            'max_group_mae_m': stability['max_group_mae_m'],
                            'max_relative_change_q': stability['max_relative_change_q']})
        except (OSError, ValueError, np.linalg.LinAlgError, OverflowError) as exc:
            failures.append({'path': path, 'error': str(exc)})
    if not samples:
        raise RuntimeError('Не удалось обработать ни одного примера')
    percentiles = {
        name: {str(p): float(np.percentile([sample[name] for sample in samples], p))
               for p in (50, 90, 95)}
        for name in ('max_group_mae_m', 'max_relative_change_q', 'complex_rmse')
    }
    report = {'checkpoint': str(args.checkpoint), 'manifest': str(args.manifest),
              'noise_level': args.noise, 'perturbations': args.perturbations, 'seed': args.seed,
              'attempted': len(paths), 'succeeded': len(samples), 'failures': failures,
              'percentiles': percentiles, 'samples': samples,
              'note': 'Шум задан в линейном масштабе S; пороги доверия не откалиброваны.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in report.items() if key != 'samples'},
                     ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
