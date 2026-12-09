"""Воспроизводимое разбиение электродинамических файлов по относительным путям."""

import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path)
    parser.add_argument('--output', type=Path, default=Path('artifacts/case02/em-splits'))
    parser.add_argument('--seed', default='42')
    args = parser.parse_args()
    paths = sorted(path.relative_to(args.directory).as_posix()
                   for path in args.directory.rglob('*.s2p'))
    if not paths:
        parser.error('Файлы .s2p не найдены')
    splits = {'dev': [], 'holdout': []}
    for path in paths:
        digest = hashlib.sha256(f'{args.seed}:{path}'.encode('utf-8')).digest()
        split = 'holdout' if int.from_bytes(digest[:8], 'big') % 5 == 0 else 'dev'
        splits[split].append(path)
    args.output.mkdir(parents=True, exist_ok=True)
    for split, entries in splits.items():
        (args.output / f'{split}.json').write_text(
            json.dumps(entries, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps({key: len(value) for key, value in splits.items()}))


if __name__ == '__main__':
    main()
