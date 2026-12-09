"""Зафиксировать происхождение весов, данных и окружения эксперимента."""

import argparse
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform
import subprocess

import torch


def file_hash(path):
    digest = hashlib.sha256()
    with path.open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def package_version(name):
    try:
        return version(name)
    except PackageNotFoundError:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--dataset-info', type=Path, required=True)
    parser.add_argument('--manifest', type=Path, action='append', default=[])
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    checkpoint = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    info = json.loads(args.dataset_info.read_text(encoding='utf-8'))
    fingerprint = info.get('source_dataset_fingerprint')
    checkpoint_fingerprint = checkpoint.get('dataset_fingerprint')
    if checkpoint_fingerprint and checkpoint_fingerprint != fingerprint:
        raise ValueError('Чекпойнт ссылается на другой синтетический набор')
    root = Path(__file__).resolve().parents[3]
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=root, check=True,
                            capture_output=True, text=True).stdout.strip()
    status = subprocess.run(['git', 'status', '--porcelain'], cwd=root, check=True,
                            capture_output=True, text=True).stdout
    result = {
        'checkpoint': {'path': str(args.checkpoint), 'sha256': file_hash(args.checkpoint),
                       'dataset_fingerprint': checkpoint_fingerprint,
                       'seed': checkpoint.get('seed'), 'train_count': checkpoint.get('train_count'),
                       'val_count': checkpoint.get('val_count'), 'epoch': checkpoint.get('epoch'),
                       'training_config': checkpoint.get('training_config'),
                       'training_environment': checkpoint.get('environment')},
        'dataset_info': {'path': str(args.dataset_info), 'sha256': file_hash(args.dataset_info),
                         'fingerprint': fingerprint},
        'manifests': [{'path': str(path), 'sha256': file_hash(path)} for path in args.manifest],
        'current_code': {'commit': commit, 'working_tree_dirty': bool(status.strip())},
        'current_environment': {'python': platform.python_version(), 'platform': platform.platform(),
                                'packages': {name: package_version(name)
                                             for name in ('torch', 'numpy', 'scipy', 'scikit-rf')}},
        'note': ('Текущий коммит и окружение не обязательно совпадают с использованными '
                 'при обучении; хеши манифестов не подтверждают содержимое отдельных файлов.'),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(f'Манифест сохранён: {args.output}')


if __name__ == '__main__':
    main()
