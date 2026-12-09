"""Разобрать худшие результаты CNN по разным критериям на val и EM-dev."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from apps.service.inference import InferenceService
from apps.training.case02.train import DEFAULT_DATA
from docs.case02_reference import POSITIONS, SIGNS, SIGN_PRODUCTS, matrix_group_errors, read_labels


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--val-report', type=Path, required=True)
    parser.add_argument('--em-report', type=Path, required=True)
    parser.add_argument('--data', type=Path, default=DEFAULT_DATA)
    parser.add_argument('--em-root', type=Path, required=True)
    parser.add_argument('--em-manifest', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--ranges', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    reports = [json.loads(p.read_text(encoding='utf-8')) for p in (args.val_report, args.em_report)]
    sha = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
    for report, split, manifest in zip(reports, ('val', 'em'), (args.data / 'manifest_val.csv', args.em_manifest)):
        if report['split'] != split or report['checkpoint_sha256'] != sha(args.checkpoint) or report['manifest_sha256'] != sha(manifest) or report['ranges_sha256'] != sha(args.ranges):
            parser.error('Отчёт, checkpoint или манифест не совпадают с исходным экспериментом')
    val = [x for x in reports[0]['samples']['cnn'] if x['status'] == 'ok']
    em = [x for x in reports[1]['samples']['cnn'] if x['status'] == 'ok']
    if not val or not em:
        parser.error('Нет успешных примеров в одном из отчётов')
    selected = {}
    for kind, key in [('cross', lambda x: x['m_group_mae']['cross']),
                      ('diagonal', lambda x: x['m_group_mae']['diagonal']),
                      ('q', lambda x: x['q_ape_percent']),
                      ('response', lambda x: x['response_rmse'])]:
        path = max(val, key=key)['path']
        selected.setdefault(path, []).append(kind)
    em_path = max(em, key=lambda x: x['response_rmse'])['path']
    params = json.loads(args.ranges.read_text(encoding='utf-8'))['parameters']
    if [p['name'] for p in params] != [f'M{i + 1}_{j + 1}' for i, j in POSITIONS] + ['log_Q']:
        parser.error('Порядок границ не соответствует POSITIONS и log(Q)')
    lower = np.array([p['train_min'] for p in params]); upper = np.array([p['train_max'] for p in params])
    margin = .1 * (upper - lower)
    service = InferenceService(args.checkpoint, (lower-margin, upper+margin), method_options={'cnn_trf': {'max_nfev': 100}})
    torch.set_num_threads(1)
    samples = []
    for split, path, reasons, root in ([('val', p, reason, args.data) for p, reason in selected.items()] +
                                        [('em', em_path, ['response'], args.em_root)]):
        sample = {'split': split, 'path': path, 'selection': reasons, 'input_sha256': sha(root / path), 'methods': {}}
        if split == 'val':
            truth_m, truth_q = read_labels(root / path)
            sample['reference'] = {'M': truth_m.tolist(), 'Q': truth_q}
        for method in ('cnn', 'cnn_trf'):
            response = service.infer_file(root / path, method=method)
            item = {'status': response['status'], 'error': response['error']}
            if response['status'] == 'ok':
                out = response['result']
                item.update(frequencies_hz=out['frequencies_hz'], s_observed=out['s_observed'],
                            s_reconstructed=out['s_reconstructed'], response_rmse=response['validation']['response_rmse'],
                            diagnostics=response['diagnostics'])
                if split == 'em':
                    item.update(M=out['M'], Q=out['Q'])
                if split == 'val':
                    pred = np.asarray(out['M']); t = np.array([truth_m[i,j] for i,j in POSITIONS]); p = np.array([pred[i,j] for i,j in POSITIONS])
                    signs = SIGNS[np.argmin(np.abs(SIGN_PRODUCTS * t[None, :] - p[None, :]).sum(axis=1))]
                    item.update(M_aligned=(signs[:,None] * pred * signs[None,:]).tolist(), Q=out['Q'],
                                m_group_mae=matrix_group_errors(truth_m, pred),
                                q_ape_percent=float(100*abs(out['Q']-truth_q)/truth_q))
            sample['methods'][method] = item
        samples.append(sample)
        print(split, path, reasons, {k: v['status'] for k,v in sample['methods'].items()}, flush=True)
    result = {'val_report_sha256': sha(args.val_report), 'em_report_sha256': sha(args.em_report),
              'checkpoint_sha256': sha(args.checkpoint), 'ranges_sha256': sha(args.ranges),
              'note': 'Худшие примеры выбраны по CNN; EM не содержит истинных M/Q. Границы M/Q эмпирические.',
              'samples': samples}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, separators=(',', ':'), allow_nan=False)+'\n', encoding='utf-8')


if __name__ == '__main__':
    main()
