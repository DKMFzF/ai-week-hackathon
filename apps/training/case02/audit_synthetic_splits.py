"""Проверить списки синтетических train, val и test по путям, ID и хешам файлов."""

import argparse
import csv
import json
from pathlib import Path

from apps.training.case02.train import DEFAULT_DATA


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    seen = {key: {} for key in ('path', 'sample_id', 'sha256')}
    counts = {}
    duplicate_within = {}
    shared = {}
    for split in ('train', 'val', 'test'):
        counts[split] = 0
        duplicate_within[split] = {key: 0 for key in seen}
        local_seen = {key: set() for key in seen}
        with (args.data / f'manifest_{split}.csv').open(newline='', encoding='utf-8-sig') as file:
            for row in csv.DictReader(file):
                counts[split] += 1
                for key, values in seen.items():
                    value = row.get(key)
                    if not value:
                        raise ValueError(f'Отсутствует {key} в {split}, строка {counts[split]}')
                    if value in local_seen[key]:
                        duplicate_within[split][key] += 1
                    local_seen[key].add(value)
                    previous = values.get(value)
                    if previous is not None and previous != split:
                        pair = f'{previous}_{split}'
                        if pair not in shared:
                            shared[pair] = {name: 0 for name in seen}
                        shared[pair][key] += 1
                    elif previous is None:
                        values[value] = split
    result = {'counts': counts, 'duplicate_within': duplicate_within, 'shared': shared,
              'note': ('Сравнены значения из манифестов без повторного хеширования файлов. '
                       'Хеши целых файлов включают заголовки и не исключают повторов откликов '
                       'или параметров при разных заголовках.')}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
