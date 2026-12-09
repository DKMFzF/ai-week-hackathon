"""Замер стоимости этапов и повторных вызовов ML-инференса на CPU."""

import argparse
import hashlib
import json
import os
import platform
import resource
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch

from apps.service.case02 import Extractor
from apps.service.inference import InferenceService
from docs.case02_reference import POSITIONS, forward_s, read_s2p


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def measure(fn, repeats):
    values = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        values.append(time.perf_counter() - start)
    return {'first_seconds': values[0], 'warm_median_seconds': float(np.median(values[1:])),
            'warm_p95_seconds': float(np.percentile(values[1:], 95)), 'samples_seconds': values}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', type=Path)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--ranges', type=Path, required=True)
    parser.add_argument('--repeats', type=int, default=6)
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.repeats < 2 or args.threads < 1:
        parser.error('Нужно хотя бы два повтора и один поток')
    torch.set_num_threads(args.threads)
    params = json.loads(args.ranges.read_text(encoding='utf-8'))['parameters']
    if [p['name'] for p in params] != [f'M{i+1}_{j+1}' for i, j in POSITIONS] + ['log_Q']:
        parser.error('Порядок границ не соответствует POSITIONS и log(Q)')
    lo = np.array([p['train_min'] for p in params]); hi = np.array([p['train_max'] for p in params])
    margin = .1 * (hi-lo)
    stages = {}
    stages['read_s2p'] = measure(lambda: read_s2p(args.file), args.repeats)
    frequencies, s = read_s2p(args.file)
    stages['load_checkpoint'] = measure(lambda: Extractor(args.checkpoint), args.repeats)
    extractor = Extractor(args.checkpoint)
    stages['extractor_including_reconstruction'] = measure(lambda: extractor.extract(frequencies, s), args.repeats)
    prediction = extractor.extract(frequencies, s)
    stages['forward_reconstruction_only'] = measure(lambda: forward_s(frequencies, prediction['M'], prediction['Q']), args.repeats)
    service = InferenceService(args.checkpoint, (lo-margin, hi+margin), method_options={
        'cnn_trf': {'max_nfev': 100}, 'de': {'seed': 42, 'maxiter': 2, 'popsize': 1}})
    methods = {}
    for name in ('cnn', 'cnn_trf', 'de'):
        samples = []
        for _ in range(args.repeats):
            start = time.perf_counter()
            response = service.infer_file(args.file, method=name)
            row = {'wall_seconds': time.perf_counter()-start, 'status': response['status'], 'error': response['error']}
            if response['status'] == 'ok':
                row['duration_seconds'] = response['diagnostics']['duration_seconds']
                detail = response['diagnostics']['method']
                row['forward_calls'] = detail.get('forward_calls')
                if name == 'de':
                    row['de_converged'] = detail.get('de_converged')
            samples.append(row)
        warm = [s['wall_seconds'] for s in samples[1:]]
        methods[name] = {'first_seconds': samples[0]['wall_seconds'],
                         'warm_median_seconds': float(np.median(warm)),
                         'warm_p95_seconds': float(np.percentile(warm, 95)), 'samples': samples}
    result = {'file': str(args.file), 'file_sha256': digest(args.file), 'checkpoint_sha256': digest(args.checkpoint),
              'ranges_sha256': digest(args.ranges), 'frequency_count': len(frequencies),
              'device': 'cpu', 'batch_size': 1, 'torch_threads': args.threads,
              'thread_env': {key: os.environ.get(key) for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS')},
              'python': platform.python_version(), 'platform': platform.platform(),
              'packages': {p: version(p) for p in ('numpy', 'scipy', 'torch', 'scikit-rf')},
              'dtype': {'S_and_forward': 'complex128 / float64', 'cnn_input': 'float32'},
              'process_peak_rss_bytes': (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss *
                                         (1024 if platform.system() == 'Linux' else 1)),
              'stages': stages, 'methods': methods,
              'note': ('Первый вызов в текущем процессе, не холодный запуск ОС. '
                       'Пиковая память относится ко всему процессу. '
                       'TRF и DE используют экспериментальные границы; DE может не сойтись.')}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps({name: {k: v for k,v in method.items() if k != 'samples'} for name,method in methods.items()}, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
