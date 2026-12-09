"""Сверить размер и SHA-256 синтетических файлов с их манифестом."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

from apps.training.case02.train import DEFAULT_DATA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--split', choices=['train', 'val'], required=True)
    parser.add_argument('--limit', type=int, default=1000)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error('--limit должен быть положительным')
    attempted, failures = 0, []
    with (args.data / f'manifest_{args.split}.csv').open(newline='', encoding='utf-8-sig') as file:
        for row in csv.DictReader(file):
            if attempted >= args.limit:
                break
            attempted += 1
            try:
                content = (args.data / row['path']).read_bytes()
                if len(content) != int(row['size_bytes']):
                    raise ValueError('Размер не совпадает с манифестом')
                if hashlib.sha256(content).hexdigest() != row['sha256']:
                    raise ValueError('SHA-256 не совпадает с манифестом')
            except (OSError, ValueError, KeyError) as exc:
                failures.append({'path': row.get('path'), 'error': str(exc)})
    if not attempted:
        raise ValueError('В манифесте нет файлов')
    report = {'split': args.split, 'selection': 'первые записи манифеста',
              'attempted': attempted, 'succeeded': attempted - len(failures), 'failures': failures,
              'note': 'Проверены размер и хеш файла, не независимость или корректность меток.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
