"""Сравнить ошибки отклика synthetic val и EM-dev по папкам и частотным сеткам."""

import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from apps.service.test.case02 import Extractor
from apps.training.case02.train import DEFAULT_DATA
from docs.case02_reference import read_s2p, validate_parameters


def digest(path):
    with path.open('rb') as file:
        return hashlib.file_digest(file, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--em-root', type=Path, required=True)
    parser.add_argument('--em-manifest', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--per-group', type=int, default=50)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.per_group < 1:
        parser.error('--per-group должен быть положительным')
    grouped = defaultdict(list)
    for path in json.loads(args.em_manifest.read_text(encoding='utf-8')):
        grouped[str(Path(path).parent)].append(path)
    if not grouped:
        parser.error('EM-манифест пуст')
    chosen = [(group, path) for group in sorted(grouped) for path in sorted(grouped[group])[:args.per_group]]
    with (args.data / 'manifest_val.csv').open(newline='', encoding='utf-8-sig') as file:
        val = [row['path'] for row in csv.DictReader(file)]
    if len(val) < len(chosen):
        parser.error('Недостаточно val файлов для одинакового количества примеров')
    selected = [('synthetic_val', 'val', path, args.data) for path in val[:len(chosen)]]
    selected += [('em_dev', group, path, args.em_root) for group, path in chosen]
    torch.set_num_threads(1)
    extractor = Extractor(args.checkpoint)
    samples = []
    for domain, group, path, root in selected:
        record = {'domain': domain, 'group': group, 'path': path}
        try:
            frequencies, observed = read_s2p(root / path)
            result = extractor.extract(frequencies, observed)
            validate_parameters(result['M'], result['Q'])
            predicted = result['s_reconstructed']
            record.update(status='ok', error=None, input_sha256=digest(root / path),
                          grid={'count': len(frequencies), 'first_hz': float(frequencies[0]),
                                'last_hz': float(frequencies[-1]),
                                'sha256_float64_le': hashlib.sha256(np.asarray(frequencies, dtype='<f8').tobytes()).hexdigest()},
                          components={})
            for name, i, j in (('S11',0,0), ('S21',1,0), ('S22',1,1)):
                a, b = observed[:,i,j], predicted[:,i,j]
                difference = b-a
                valid = (np.abs(a) > 1e-12) & (np.abs(b) > 1e-12)
                weights = np.abs(a[valid])
                phase = (float(np.average(np.abs(np.angle(b[valid]*np.conj(a[valid]))), weights=weights))
                         if weights.size else None)
                record['components'][name] = {'complex_rmse': float(np.sqrt(np.mean(np.abs(difference)**2))),
                                               'phase_abs_weighted_rad': phase,
                                               'phase_points': int(np.count_nonzero(valid))}
        except (OSError, ValueError, np.linalg.LinAlgError, OverflowError) as exc:
            record.update(status='error', error=str(exc))
        samples.append(record)
    stats = {}
    for domain, group in sorted({(x['domain'], x['group']) for x in samples}):
        subset = [x for x in samples if (x['domain'], x['group']) == (domain, group)]
        ok = [x for x in subset if x['status'] == 'ok']
        metrics = {}
        for channel in ('S11','S21','S22'):
            metrics[channel] = {}
            for field in ('complex_rmse','phase_abs_weighted_rad'):
                values = [x['components'][channel][field] for x in ok if x['components'][channel][field] is not None]
                metrics[channel][field] = ({'median': float(np.median(values)), 'p95': float(np.percentile(values,95))} if values else None)
        stats[domain + ':' + group] = {'attempted': len(subset), 'succeeded': len(ok), 'metrics': metrics}
    result = {'checkpoint_sha256': digest(args.checkpoint), 'em_manifest_sha256': digest(args.em_manifest),
              'val_manifest_sha256': digest(args.data / 'manifest_val.csv'), 'per_em_folder': args.per_group,
              'selection': 'первые val и первые по имени файлы каждой EM-папки', 'summary': stats, 'samples': samples,
              'note': ('Папка источника не доказывает независимость геометрий. Фаза — средняя абсолютная '
                       'угловая разность с весом |S наблюдаемого|, при |S наблюдаемого| и |S предсказанного| > 1e-12. '
                       'Фазовые ошибки не имеют согласованного порога. Меток M/Q для EM нет.')}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, separators=(',', ':'), allow_nan=False)+'\n', encoding='utf-8')
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
