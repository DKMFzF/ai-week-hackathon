"""Проверить пересечение путей и совпадающих геометрий EM-выборок."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree


def geometry(path):
    with path.open(encoding='utf-8-sig') as file:
        for line in file:
            if line.startswith('! Parameters = {'):
                fields = line.split('{', 1)[1].split('}', 1)[0].split(';')
                values = sorted((key.strip(), float(value)) for key, value in
                                (field.split('=', 1) for field in fields if field.strip()))
                return dict(values)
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
    dev_values = [geometry(args.directory / path) for path in dev]
    holdout_values = [geometry(args.directory / path) for path in holdout]
    keys = sorted(dev_values[0])
    if any(sorted(item) != keys for item in dev_values + holdout_values):
        raise ValueError('Несовпадающий набор параметров геометрии')
    dev_geometry = {hashlib.sha256(json.dumps(sorted(item.items())).encode()).hexdigest() for item in dev_values}
    holdout_geometry = {hashlib.sha256(json.dumps(sorted(item.items())).encode()).hexdigest() for item in holdout_values}
    dev_array = np.array([[item[key] for key in keys] for item in dev_values])
    holdout_array = np.array([[item[key] for key in keys] for item in holdout_values])
    scale = np.ptp(dev_array, axis=0)
    if np.any(scale == 0) or not np.isfinite(dev_array).all() or not np.isfinite(holdout_array).all():
        raise ValueError('Геометрия не конечна или параметр постоянен в dev')
    distances, _ = cKDTree(dev_array / scale).query(holdout_array / scale, p=np.inf)
    report = {'dev_manifest': str(args.dev), 'holdout_manifest': str(args.holdout),
              'dev_count': len(dev), 'holdout_count': len(holdout),
              'duplicate_paths_within_dev': len(dev) - len(set(dev)),
              'duplicate_paths_within_holdout': len(holdout) - len(set(holdout)),
              'shared_paths': len(set(dev) & set(holdout)),
              'shared_exact_geometries': len(dev_geometry & holdout_geometry),
              'nearest_dev_linf_range_normalized': {
                  'min': float(np.min(distances)), 'median': float(np.median(distances)),
                  'max': float(np.max(distances)),
              },
              'note': ('Расстояние до ближайшей dev-геометрии: максимум абсолютных разностей '
                       'параметров, нормированных диапазоном каждого параметра в dev. '
                       'Порог близости и правила группировки не согласованы; эти расстояния '
                       'не подтверждают независимость связанных вариантов.')}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
