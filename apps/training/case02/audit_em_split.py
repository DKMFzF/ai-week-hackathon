"""Проверить пересечение путей и совпадающих геометрий EM-выборок."""

import argparse
import hashlib
import json
from pathlib import Path


def geometry(path):
    with path.open(encoding='utf-8-sig') as file:
        for line in file:
            if line.startswith('! Parameters = {'):
                fields = line.split('{', 1)[1].split('}', 1)[0].split(';')
                values = sorted((key.strip(), float(value)) for key, value in
                                (field.split('=', 1) for field in fields if field.strip()))
                return hashlib.sha256(json.dumps(values).encode('utf-8')).hexdigest()
            if line.lstrip().startswith('#'):
                break
    raise ValueError(f'Нет параметров геометрии: {path}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--dev', type=Path, required=True)
    parser.add_argument('--holdout', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    dev = json.loads(args.dev.read_text(encoding='utf-8'))
    holdout = json.loads(args.holdout.read_text(encoding='utf-8'))
    dev_geometry = {geometry(args.directory / path) for path in dev}
    holdout_geometry = {geometry(args.directory / path) for path in holdout}
    report = {'dev_manifest': str(args.dev), 'holdout_manifest': str(args.holdout),
              'dev_count': len(dev), 'holdout_count': len(holdout),
              'duplicate_paths_within_dev': len(dev) - len(set(dev)),
              'duplicate_paths_within_holdout': len(holdout) - len(set(holdout)),
              'shared_paths': len(set(dev) & set(holdout)),
              'shared_exact_geometries': len(dev_geometry & holdout_geometry),
              'note': 'Проверены точные совпадения геометрии; близкие или связанные варианты могут оставаться.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
