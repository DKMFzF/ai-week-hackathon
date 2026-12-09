"""Сформировать паспорт кандидата из сохранённого чекпойнта CNN."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from docs.case02_reference import BW_HZ, F0_HZ, POSITIONS


def sha256(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    grid = np.asarray(checkpoint['frequencies_hz'], dtype=float)
    if grid.shape != (256,) or not np.isfinite(grid).all() or np.any(np.diff(grid) <= 0):
        raise ValueError('Ожидается возрастающая сетка модели из 256 конечных частот')
    for key in ('target_mean', 'target_std'):
        values = np.asarray(checkpoint[key])
        if values.shape != (30,) or not np.isfinite(values).all():
            raise ValueError(f'{key} должен содержать 30 конечных чисел')
    if np.any(np.asarray(checkpoint['target_std']) <= 0):
        raise ValueError('Масштабы нормализации должны быть положительными')
    model = {'status': 'candidate', 'checkpoint': str(args.checkpoint),
             'sha256': sha256(args.checkpoint), 'topology': 'case02_12',
             'resonators': 12, 'ports': 2, 'm_shape': [14, 14],
             'positions': [[i + 1, j + 1] for i, j in POSITIONS],
             'q': 'общая ненагруженная добротность, Q > 0',
             'frequency_unit': 'Hz', 'input_grid_min_hz': float(grid[0]),
             'input_grid_max_hz': float(grid[-1]), 'grid_points': len(grid),
             'frequency_grid_hz': grid.tolist(),
             'f0_hz': F0_HZ, 'bandwidth_hz': BW_HZ,
             'dataset_fingerprint': checkpoint.get('dataset_fingerprint'),
             'seed': checkpoint.get('seed'), 'train_count': checkpoint.get('train_count'),
             'val_count': checkpoint.get('val_count'), 'epoch': checkpoint.get('epoch'),
             'validation_loss': checkpoint.get('val_loss'),
             'training_config': checkpoint.get('training_config'),
             'environment': checkpoint.get('environment'),
             'preparation_seconds': checkpoint.get('preparation_seconds'),
             'training_seconds_to_checkpoint': checkpoint.get('training_seconds_to_checkpoint'),
             'confidence_thresholds': None,
             'note': 'Паспорт кандидата не означает приёмку и не заменяет оценку качества.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(model, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(f"Паспорт сохранён: {args.output}; SHA-256 весов: {model['sha256']}")


if __name__ == '__main__':
    main()
