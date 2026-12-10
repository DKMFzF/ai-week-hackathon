"""Сравнить методы через единый контракт на synthetic val или EM-dev."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from apps.service.inference import InferenceService
from apps.training.case02.data import SyntheticDataset
from apps.training.case02.train import DEFAULT_DATA
from docs.case02_reference import POSITIONS, matrix_group_errors, read_labels, response_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--ranges', type=Path, required=True)
    parser.add_argument('--em-root', type=Path)
    parser.add_argument('--em-manifest', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--limit', type=int, default=5)
    parser.add_argument('--margin', type=float, default=0.1)
    parser.add_argument('--methods', nargs='+', default=['cnn', 'trf', 'cnn_trf', 'de_trf', 'cnn_local'])
    parser.add_argument('--method-options', default='{}', help='JSON с настройками методов')
    args = parser.parse_args()
    if set(args.methods) & {'cnn', 'cnn_trf', 'cnn_local'} and args.checkpoint is None:
        parser.error('Для CNN-методов требуется --checkpoint')
    if args.limit < 1 or not np.isfinite(args.margin) or args.margin < 0:
        parser.error('Размер и запас границ должны быть допустимыми')
    if (args.em_root is None) != (args.em_manifest is None):
        parser.error('--em-root и --em-manifest задаются вместе')
    params = json.loads(args.ranges.read_text(encoding='utf-8'))['parameters']
    if [p['name'] for p in params] != [f'M{i + 1}_{j + 1}' for i, j in POSITIONS] + ['log_Q']:
        parser.error('Порядок границ должен соответствовать POSITIONS и log_Q')
    lower = np.array([p['train_min'] for p in params])
    upper = np.array([p['train_max'] for p in params])
    margin = args.margin * (upper - lower)
    try:
        method_options = json.loads(args.method_options)
        if not isinstance(method_options, dict):
            raise ValueError('Ожидается JSON-объект')
        service = InferenceService(args.checkpoint, (lower - margin, upper + margin),
                                   method_options=method_options)
    except (ValueError, TypeError) as exc:
        parser.error(f'Некорректный --method-options: {exc}')
    unknown = set(args.methods) - service.methods.keys()
    if unknown:
        parser.error('Неизвестные методы: ' + ', '.join(sorted(unknown)))
    if args.em_manifest:
        paths = json.loads(args.em_manifest.read_text(encoding='utf-8'))[:args.limit]
        root, split = args.em_root, 'em'
    else:
        dataset = SyntheticDataset(args.data, 'val', args.limit)
        paths, root, split = dataset.paths, dataset.root, 'val'
    if not paths:
        parser.error('Выборка пуста')
    torch.set_num_threads(1)
    results = {method: [] for method in args.methods}
    responses = {method: [] for method in args.methods}
    for path in paths:
        for method in args.methods:
            start = time.perf_counter()
            response = service.infer_file(root / path, method=method)
            sample = {'path': path, 'status': response['status'],
                      'seconds': time.perf_counter() - start, 'error': response['error']}
            if response['status'] == 'ok':
                result = response['result']
                observed = result['s_observed']
                reconstructed = result['s_reconstructed']
                observed = np.asarray(observed['real']) + 1j * np.asarray(observed['imag'])
                reconstructed = np.asarray(reconstructed['real']) + 1j * np.asarray(reconstructed['imag'])
                responses[method].append((observed, reconstructed))
                sample.update({'response_rmse': response['validation']['response_rmse'],
                               'confidence': response['validation']['confidence'],
                               'diagnostics': response['diagnostics']})
                if split == 'val':
                    reference_m, reference_q = read_labels(root / path)
                    sample['m_group_mae'] = matrix_group_errors(reference_m, result['M'])
                    sample['q_ape_percent'] = float(100 * abs(result['Q'] - reference_q) / reference_q)
            results[method].append(sample)
    summary = {}
    for method, samples in results.items():
        ok = [sample for sample in samples if sample['status'] == 'ok']
        summary[method] = {'attempted': len(samples), 'succeeded': len(ok),
                           'mean_response_rmse': float(np.mean([s['response_rmse'] for s in ok])) if ok else None,
                           'mean_seconds_all': float(np.mean([s['seconds'] for s in samples]))}
        if responses[method] and len({pair[0].shape for pair in responses[method]}) == 1:
            summary[method]['response_metrics'] = response_metrics(
                [pair[0] for pair in responses[method]], [pair[1] for pair in responses[method]])
        else:
            summary[method]['response_metrics'] = None
        if split == 'val' and ok:
            summary[method]['mean_q_ape_percent'] = float(np.mean([s['q_ape_percent'] for s in ok]))
            summary[method]['mean_m_group_mae'] = {
                group: float(np.mean([s['m_group_mae'][group] for s in ok]))
                for group in ('diagonal', 'near', 'cross', 'ports')}
    report = {'split': split, 'selection': 'первые записи манифеста', 'checkpoint': str(args.checkpoint) if args.checkpoint else None,
              'ranges': str(args.ranges), 'margin': args.margin, 'method_options': method_options,
              'summary': summary, 'samples': results,
              'note': ('Эмпирические границы с запасом не являются физическими. '
                       'Бюджеты методов различаются; время включает загрузку модели и сериализацию ответа.')}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
