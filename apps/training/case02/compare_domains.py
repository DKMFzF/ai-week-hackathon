"""Сравнить распределения ошибок из отчётов synthetic val и EM-dev."""

import argparse
import json
from pathlib import Path

import numpy as np


def summarize(report):
    samples = report['samples']
    if not samples:
        raise ValueError('В отчёте нет результатов по примерам')
    metrics = {}
    for metric in ('total', 'S11', 'S21', 'S22'):
        values = [sample['complex_rmse'] if metric == 'total'
                  else sample['component_complex_rmse'][metric] for sample in samples]
        metrics[metric] = {str(p): float(np.percentile(values, p)) for p in (50, 90, 95)}
    return {'attempted': report['attempted'], 'succeeded': report['succeeded'],
            'failures': len(report['failures']), 'complex_rmse_percentiles': metrics,
            'response_metrics': report['response_metrics']}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--synthetic', type=Path, required=True)
    parser.add_argument('--em', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    synthetic = json.loads(args.synthetic.read_text(encoding='utf-8'))
    em = json.loads(args.em.read_text(encoding='utf-8'))
    if Path(synthetic['checkpoint']).resolve() != Path(em['checkpoint']).resolve():
        raise ValueError('Отчёты должны относиться к одному пути чекпойнта')
    if synthetic.get('split') != 'val':
        raise ValueError('Для сравнения кандидатов нужен отчёт synthetic val')
    report = {'checkpoint': synthetic['checkpoint'],
              'synthetic_report': str(args.synthetic), 'em_report': str(args.em),
              'synthetic': summarize(synthetic), 'em': summarize(em),
              'note': ('Сравнение распределений ошибок отклика не измеряет ошибки M/Q на EM. '
                       'Совпадение пути весов не подтверждает, что файл не изменился между запусками.')}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
