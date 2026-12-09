"""Измерить диапазоны параметров на train и покрытие отложенной validation."""

import argparse
import json
from pathlib import Path

import numpy as np

from apps.training.case02.data import SyntheticDataset, target_from_file
from apps.training.case02.train import DEFAULT_DATA
from docs.case02_reference import POSITIONS


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--train-limit', type=int, default=10000)
    parser.add_argument('--val-limit', type=int, default=1000)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.train_limit < 1 or args.val_limit < 1:
        parser.error('Размеры выборок должны быть положительными')
    train = SyntheticDataset(args.data, 'train', args.train_limit)
    validation = SyntheticDataset(args.data, 'val', args.val_limit)
    train_values = np.stack([target_from_file(train.root / path) for path in train.paths])
    val_values = np.stack([target_from_file(validation.root / path) for path in validation.paths])
    lower, upper = train_values.min(axis=0), train_values.max(axis=0)
    names = [f'M{i + 1}_{j + 1}' for i, j in POSITIONS] + ['log_Q']
    parameters = []
    for i, name in enumerate(names):
        parameters.append({'name': name, 'train_min': float(lower[i]), 'train_max': float(upper[i]),
                           'train_std': float(train_values[:, i].std()),
                           'val_min': float(val_values[:, i].min()), 'val_max': float(val_values[:, i].max()),
                           'val_outside_train': int(np.count_nonzero(
                               (val_values[:, i] < lower[i]) | (val_values[:, i] > upper[i])))})
    info = json.loads((args.data / 'dataset_info.json').read_text(encoding='utf-8'))
    report = {'dataset_fingerprint': info['source_dataset_fingerprint'], 'train_count': len(train),
              'validation_count': len(validation), 'selection': 'первые записи манифеста',
              'parameter_space': '29 элементов POSITIONS и log(Q)', 'parameters': parameters,
              'note': 'Наблюдаемые диапазоны не являются физическими ограничениями модели.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
