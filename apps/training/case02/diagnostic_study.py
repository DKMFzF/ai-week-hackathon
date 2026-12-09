"""Исследовать связь диагностик с ошибками M и Q на синтетической validation."""

import argparse
import json
from pathlib import Path
import warnings

import numpy as np
from scipy.stats import ConstantInputWarning, spearmanr
import torch

from apps.service.analysis import analyze
from apps.service.case02 import Extractor
from apps.training.case02.data import SyntheticDataset
from apps.training.case02.train import DEFAULT_DATA
from docs.case02_reference import matrix_group_errors, read_labels, read_s2p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--checkpoint', type=Path, default=Path('artifacts/case02/cnn.pt'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=1000)
    parser.add_argument('--noise', type=float, default=1e-4)
    parser.add_argument('--perturbations', type=int, default=3)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error('--limit должен быть положительным')
    torch.set_num_threads(1)
    extractor = Extractor(args.checkpoint)
    dataset = SyntheticDataset(args.data, 'val', args.limit)
    samples, failures = [], []
    for index, path in enumerate(dataset.paths):
        try:
            frequencies, s = read_s2p(dataset.root / path)
            result = analyze(extractor, frequencies, s, topology='case02_12', noise_level=args.noise,
                             perturbations=args.perturbations, seed=args.seed + index)
            reference_m, reference_q = read_labels(dataset.root / path)
            errors = matrix_group_errors(reference_m, result['M'])
            stability = result['checks']['stability']
            samples.append({'path': path, 'response_rmse': result['complex_rmse'],
                            'stability_m': stability['max_group_mae_m'],
                            'stability_q': stability['max_relative_change_q'],
                            'm_group_mae': errors, 'm_max_group_mae': max(errors.values()),
                            'q_relative_error': abs(result['Q'] - reference_q) / reference_q})
        except (OSError, ValueError, np.linalg.LinAlgError, OverflowError) as exc:
            failures.append({'path': path, 'error': str(exc)})
    if not samples:
        raise RuntimeError('Не удалось обработать ни одного примера')
    correlations = {}
    for diagnostic in ('response_rmse', 'stability_m', 'stability_q'):
        correlations[diagnostic] = {}
        for error in ('m_max_group_mae', 'q_relative_error'):
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', ConstantInputWarning)
                coefficient = spearmanr([s[diagnostic] for s in samples], [s[error] for s in samples]).statistic
            correlations[diagnostic][error] = float(coefficient) if np.isfinite(coefficient) else None
    result = {'checkpoint': str(args.checkpoint), 'split': 'val',
              'selection': 'первые записи манифеста', 'attempted': len(dataset),
              'succeeded': len(samples), 'failures': failures, 'noise_level': args.noise,
              'perturbations': args.perturbations, 'seed': args.seed,
              'spearman_correlations': correlations, 'samples': samples,
              'note': 'Исследовательские корреляции не являются порогами или калибровкой доверия.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps({key: value for key, value in result.items() if key != 'samples'}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
