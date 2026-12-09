"""Замер времени загрузки модели и обработки одного S2P-файла."""

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch

from apps.service.case02 import Extractor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', type=Path)
    parser.add_argument('--checkpoint', type=Path, default=Path('artifacts/case02/cnn.pt'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=10)
    parser.add_argument('--threads', type=int, default=1)
    args = parser.parse_args()
    if args.repeats < 1 or args.threads < 1:
        parser.error('Число повторов и потоков должно быть положительным')
    torch.set_num_threads(args.threads)
    start = time.perf_counter()
    extractor = Extractor(args.checkpoint)
    load_seconds = time.perf_counter() - start
    extractor.extract_file(args.file)
    timings = []
    for _ in range(args.repeats):
        start = time.perf_counter()
        extractor.extract_file(args.file)
        timings.append(time.perf_counter() - start)
    report = {
        'file': str(args.file), 'checkpoint': str(args.checkpoint),
        'platform': platform.platform(), 'machine': platform.machine(),
        'processor': platform.processor(), 'python': platform.python_version(),
        'torch': torch.__version__, 'device': 'cpu', 'threads': args.threads,
        'batch_size': 1, 'warmup_runs': 1, 'repeats': args.repeats,
        'model_load_seconds': load_seconds,
        'processing_includes': 'чтение S2P, предобработка, CNN и прямой расчёт',
        'processing_excludes': 'загрузка модели и дополнительные проверки устойчивости',
        'mean_seconds': float(np.mean(timings)), 'median_seconds': float(np.median(timings)),
        'p95_seconds': float(np.percentile(timings, 95)), 'samples_seconds': timings,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
