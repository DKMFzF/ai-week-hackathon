"""Составить индекс локальных артефактов compact CNN без копирования весов и данных."""

import argparse
import hashlib
from importlib.metadata import version
import json
import platform
from pathlib import Path

import numpy as np
import torch

from apps.training.case02.train import DEFAULT_DATA


def sha256(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--artifacts', type=Path, default=Path('artifacts/case02'))
    parser.add_argument('--passport', type=Path, default=Path('modules/extract_mq/passport.json'))
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    paths = {
        'checkpoint': args.artifacts / 'cnn-compact.pt',
        'onnx': args.artifacts / 'cnn-compact.onnx',
        'onnx_metadata': args.artifacts / 'cnn-compact.json',
        'training_log': args.artifacts / 'cnn-compact-training.log',
        'validation_report': args.artifacts / 'cnn-compact-val.json',
        'draft_passport': args.passport,
        'dataset_info': args.data / 'dataset_info.json',
        **{f'manifest_{split}': args.data / f'manifest_{split}.csv' for split in ('train', 'val', 'test')},
        **{f'em_{split}_manifest': args.artifacts / 'em-splits' / f'{split}.json' for split in ('dev', 'holdout')},
    }
    artifacts = {name: {'path': str(path), 'exists': path.is_file(),
                        'sha256': sha256(path) if path.is_file() else None}
                 for name, path in paths.items()}
    checkpoint = torch.load(paths['checkpoint'], map_location='cpu', weights_only=True)
    mean = checkpoint['target_mean'].detach().cpu().numpy()
    std = checkpoint['target_std'].detach().cpu().numpy()
    frequencies = np.asarray(checkpoint['frequencies_hz'], dtype='<f8')
    metadata = {key: checkpoint.get(key) for key in ('seed', 'train_count', 'val_count', 'epoch', 'val_loss', 'dataset_fingerprint')}
    metadata.update(training_commit=checkpoint.get('git_commit'),
                    grid_count=len(frequencies), grid_first_hz=float(frequencies[0]), grid_last_hz=float(frequencies[-1]),
                    grid_sha256_float64_le=hashlib.sha256(frequencies.tobytes()).hexdigest(),
                    target_mean=mean.tolist(), target_std=std.tolist())
    result = {'artifacts': artifacts, 'checkpoint_metadata': metadata,
              'indexing_environment': {'python': platform.python_version(), 'platform': platform.platform(),
                                       'packages': {p: version(p) for p in ('numpy', 'scipy', 'torch', 'scikit-rf')}},
              'note': ('Окружение снято при индексации, а не обязательно при обучении. '
                       'Хеши манифестов не подтверждают целостность отдельных файлов данных. '
                       'Паспорт черновой, не подтверждение принятой модели.')}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps({name: item['sha256'] for name,item in artifacts.items()}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
