"""Оценка отклика на файлах электродинамического набора без меток M и Q."""

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from apps.service.case02 import Extractor
from docs.case02_reference import read_s2p, response_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('directory', type=Path, help='Корневой каталог с файлами .s2p')
    parser.add_argument('--manifest', type=Path, help='JSON-манифест путей относительно корневого каталога')
    parser.add_argument('--checkpoint', type=Path, default=Path('artifacts/case02/cnn.pt'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int)
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error('--limit должен быть положительным')
    if args.manifest:
        entries = json.loads(args.manifest.read_text(encoding='utf-8'))
        paths = [args.directory / item for item in entries]
    else:
        paths = sorted(args.directory.rglob('*.s2p'))
    if args.limit is not None:
        paths = paths[:args.limit]
    if not paths:
        parser.error('Файлы .s2p не найдены')
    torch.set_num_threads(1)
    extractor = Extractor(args.checkpoint)
    responses, reconstructed, failures = [], [], []
    reference_grid = None
    for path in paths:
        try:
            frequencies, s = read_s2p(path)
            if reference_grid is not None and not np.array_equal(frequencies, reference_grid):
                raise ValueError('Частотная сетка отличается от остальных файлов')
            result = extractor.extract(frequencies, s)
            reference_grid = frequencies
            responses.append(s)
            reconstructed.append(result['s_reconstructed'])
        except (OSError, ValueError, np.linalg.LinAlgError, OverflowError) as exc:
            failures.append({'path': str(path), 'error': str(exc)})
    if not responses:
        raise RuntimeError('Не удалось обработать ни одного примера')
    report = {'checkpoint': str(args.checkpoint), 'directory': str(args.directory),
              'manifest': str(args.manifest) if args.manifest else None,
              'attempted': len(paths), 'succeeded': len(responses), 'failures': failures,
              'response_metrics': response_metrics(responses, reconstructed)}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
