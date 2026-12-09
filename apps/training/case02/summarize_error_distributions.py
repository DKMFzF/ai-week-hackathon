"""Сводка распределений по пофайловому отчёту compare_methods."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('report', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = json.loads(args.report.read_text(encoding='utf-8'))
    summary = {}
    for method, samples in report['samples'].items():
        ok = [item for item in samples if item['status'] == 'ok']
        metrics = {'response_rmse': [item['response_rmse'] for item in ok]}
        if report['split'] == 'val':
            metrics['q_ape_percent'] = [item['q_ape_percent'] for item in ok]
            for group in ('diagonal', 'near', 'cross', 'ports'):
                metrics['m_mae_' + group] = [item['m_group_mae'][group] for item in ok]
        quantiles = {}
        for name, values in metrics.items():
            quantiles[name] = ({key: float(value) for key, value in zip(
                ('median', 'p90', 'p95'), np.quantile(values, [0.5, 0.9, 0.95]))} if values else None)
        failures = [{'path': item['path'], 'error': item['error']} for item in samples if item['status'] != 'ok']
        summary[method] = {'attempted': len(samples), 'succeeded': len(ok),
                           'failures': failures, 'quantiles_successful_only': quantiles}
    result = {'source': str(args.report),
              'source_sha256': hashlib.sha256(args.report.read_bytes()).hexdigest(),
              'split': report['split'], 'selection': report['selection'],
              'summary': summary,
              'note': 'Квантили только для успешных файлов; при разных отказах сравнение не парное.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
