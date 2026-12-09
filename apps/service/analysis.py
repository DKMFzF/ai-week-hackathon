"""Диагностика результата извлечения параметров фильтра."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from apps.service.case02 import Extractor
from docs.case02_reference import matrix_group_errors, read_s2p


def analyze(extractor, frequencies_hz, s, *, topology=None, response_limit=None,
            stability_limit=None, q_stability_limit=None, noise_level=1e-4, perturbations=3, seed=42):
    """Рассчитать M, Q и проверки; пороги задаются после калибровки."""
    if noise_level < 0 or not np.isfinite(noise_level) or perturbations < 1:
        raise ValueError('Нужны конечный неотрицательный шум и хотя бы одно возмущение')
    for limit in (response_limit, stability_limit, q_stability_limit):
        if limit is not None and (not np.isfinite(limit) or limit < 0):
            raise ValueError('Пороги должны быть конечными неотрицательными числами')
    if topology is not None and topology != 'case02_12':
        raise ValueError('Топология не поддерживается моделью')
    frequencies = np.asarray(frequencies_hz, dtype=float)
    s = np.asarray(s, dtype=np.complex128)
    result = extractor.extract(frequencies, s)
    checks = {
        'conditions': {
            'status': 'unknown' if topology is None else ('pass' if topology == 'case02_12' else 'fail'),
            'reason': 'Топология не указана' if topology is None else
                      ('Топология поддерживается' if topology == 'case02_12' else 'Топология не поддерживается'),
        },
        'range': {'status': 'pass', 'reason': 'Диапазон покрывает сетку модели',
                  'input_hz': [float(frequencies[0]), float(frequencies[-1])],
                  'model_hz': [float(extractor.grid[0]), float(extractor.grid[-1])]},
        'response': {'status': 'unknown' if response_limit is None else
                     ('pass' if result['complex_rmse'] <= response_limit else 'fail'),
                     'value': result['complex_rmse'], 'threshold': response_limit,
                     'reason': 'Комплексный RMSE для S11, S21 и S22'},
    }
    rng = np.random.default_rng(seed)
    matrix_errors, q_errors = [], []
    for _ in range(perturbations):
        noise = noise_level * (rng.standard_normal(s.shape) + 1j * rng.standard_normal(s.shape)) / np.sqrt(2)
        changed = extractor.extract(frequencies, s + noise)
        errors = matrix_group_errors(result['M'], changed['M'])
        matrix_errors.append(max(errors.values()))
        q_errors.append(abs(changed['Q'] - result['Q']) / result['Q'])
    stability = max(matrix_errors)
    stability_failed = ((stability_limit is not None and stability > stability_limit) or
                        (q_stability_limit is not None and max(q_errors) > q_stability_limit))
    stability_status = ('fail' if stability_failed else
                        'unknown' if stability_limit is None or q_stability_limit is None else 'pass')
    checks['stability'] = {
        'status': stability_status,
        'max_group_mae_m': stability, 'max_relative_change_q': max(q_errors),
        'threshold_m': stability_limit, 'threshold_q': q_stability_limit,
        'noise_level': noise_level, 'perturbations': perturbations,
        'seed': seed, 'reason': 'Изменение M после согласования знаков и относительное изменение Q',
    }
    statuses = [check['status'] for check in checks.values()]
    result['checks'] = checks
    result['confidence'] = 'red' if 'fail' in statuses else ('unknown' if 'unknown' in statuses else 'green')
    return result


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def analyze_file(checkpoint_path, file_path, **options):
    """Вернуть JSON-совместимый результат анализа файла без чтения его меток."""
    input_hash, model_hash = _sha256(file_path), _sha256(checkpoint_path)
    frequencies, s = read_s2p(file_path)
    result = analyze(Extractor(checkpoint_path), frequencies, s, **options)
    if input_hash != _sha256(file_path) or model_hash != _sha256(checkpoint_path):
        raise ValueError('Входной файл или веса изменились во время анализа')
    reconstructed = result.pop('s_reconstructed')
    result['M'] = result['M'].tolist()
    result['frequencies_hz'] = frequencies.tolist()
    result['s_input'] = {'real': s.real.tolist(), 'imag': s.imag.tolist()}
    result['s_reconstructed'] = {'real': reconstructed.real.tolist(), 'imag': reconstructed.imag.tolist()}
    result['model'] = str(checkpoint_path)
    result['provenance'] = {'input_file': str(file_path), 'input_sha256': input_hash,
                            'model_sha256': model_hash}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', type=Path)
    parser.add_argument('--checkpoint', type=Path, default=Path('artifacts/case02/cnn.pt'))
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--topology', choices=['case02_12'])
    parser.add_argument('--response-limit', type=float)
    parser.add_argument('--stability-limit', type=float)
    parser.add_argument('--q-stability-limit', type=float)
    args = parser.parse_args()
    result = analyze_file(args.checkpoint, args.file, topology=args.topology,
                          response_limit=args.response_limit, stability_limit=args.stability_limit,
                          q_stability_limit=args.q_stability_limit)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
