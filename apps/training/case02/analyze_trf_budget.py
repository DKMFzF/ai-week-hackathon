"""Повторить сложные файлы предыдущего сравнения с увеличенным бюджетом TRF."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from apps.service.inference import InferenceService
from apps.training.case02.train import DEFAULT_DATA
from docs.case02_reference import POSITIONS, matrix_group_errors, read_labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--ranges', type=Path, required=True)
    parser.add_argument('--max-nfev', type=int, default=300)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.max_nfev <= 0:
        parser.error('--max-nfev должен быть положительным')
    report = json.loads(args.report.read_text(encoding='utf-8'))
    if report['split'] != 'val':
        parser.error('Требуется отчёт synthetic val')
    if hashlib.sha256(args.checkpoint.read_bytes()).hexdigest() != report['checkpoint_sha256']:
        parser.error('Checkpoint не совпадает с исходным экспериментом')
    if hashlib.sha256(args.ranges.read_bytes()).hexdigest() != report['ranges_sha256']:
        parser.error('Диапазоны не совпадают с исходным экспериментом')
    manifest_hash = hashlib.sha256((args.data / 'manifest_val.csv').read_bytes()).hexdigest()
    if manifest_hash != report['manifest_sha256']:
        parser.error('Манифест val не совпадает с исходным экспериментом')
    cnn = {item['path']: item for item in report['samples']['cnn']}
    trf = report['samples']['cnn_trf']
    failures = [item['path'] for item in trf if item['status'] != 'ok']
    worse = sorted((item['m_group_mae']['cross'] - cnn[item['path']]['m_group_mae']['cross'], item['path'])
                   for item in trf if item['status'] == 'ok' and cnn[item['path']]['status'] == 'ok'
                   and item['m_group_mae']['cross'] > cnn[item['path']]['m_group_mae']['cross'])
    selected = failures + [path for _, path in worse[-6:][::-1]]
    params = json.loads(args.ranges.read_text(encoding='utf-8'))['parameters']
    if [p['name'] for p in params] != [f'M{i + 1}_{j + 1}' for i, j in POSITIONS] + ['log_Q']:
        parser.error('Порядок границ не соответствует POSITIONS и log_Q')
    lower = np.array([p['train_min'] for p in params])
    upper = np.array([p['train_max'] for p in params])
    margin = report['margin'] * (upper - lower)
    service = InferenceService(args.checkpoint, (lower - margin, upper + margin),
                               method_options={'cnn_trf': {'max_nfev': args.max_nfev}})
    torch.set_num_threads(1)
    samples = []
    for path in selected:
        start = time.perf_counter()
        response = service.infer_file(args.data / path, method='cnn_trf')
        sample = {'path': path, 'selection': 'prior_failure' if path in failures else 'cross_degradation',
                  'status': response['status'], 'error': response['error'],
                  'seconds': time.perf_counter() - start}
        if response['status'] == 'ok':
            output = response['result']
            m, q = read_labels(args.data / path)
            sample.update(response_rmse=response['validation']['response_rmse'],
                          m_group_mae=matrix_group_errors(m, output['M']),
                          q_ape_percent=float(100 * abs(output['Q'] - q) / q),
                          diagnostics=response['diagnostics'])
        samples.append(sample)
        print(path, sample['status'], flush=True)
    result = {'source_report': str(args.report), 'source_report_sha256': hashlib.sha256(args.report.read_bytes()).hexdigest(),
              'checkpoint_sha256': report['checkpoint_sha256'], 'ranges_sha256': report['ranges_sha256'],
              'manifest_sha256': manifest_hash, 'max_nfev': args.max_nfev, 'samples': samples,
              'note': 'Отобраны все прежние отказы и шесть наибольших ухудшений cross-MAE; выборка смещена.'}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
