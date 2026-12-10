"""Плагин извлечения M/Q: единый интерфейс для ядра платформы."""

import json
from pathlib import Path

import numpy as np

from apps.service.inference import InferenceService
from docs.case02_reference import POSITIONS, matrix_group_errors

# Границы сетки сравниваются с полосой паспорта с точностью до герца: методы
# интерполируют вход на свою сетку обучения, поэтому такая же поправка стоит
# в проверке покрытия обучающей сетки (apps/service/test/case02.py).
FREQUENCY_TOLERANCE_HZ = 1.0


def _check(kind, status='unknown', value=None, threshold=None, reason='', **details):
    return {'kind': kind, 'status': status, 'value': value, 'threshold': threshold,
            'passed': {'pass': True, 'fail': False}.get(status),
            'details': {'reason': reason, **details}}


def run(inputs: dict, config: dict, passport: dict) -> dict:
    """Выполнить расчёт по S и метаданным изделия; результат пригоден для JSON."""
    checks = [_check(kind, reason='Не выполнялась') for kind in
              ('conditions', 'ranges', 'reconstruction', 'stability')]
    result = {'schema_version': '1.0', 'status': 'error', 'method': None,
              'coupling_matrix': None, 's_params': None, 'checks': checks,
              'trust': {'status': 'unknown', 'reason': 'Расчёт не завершён'},
              'metrics': None, 'provenance': None, 'diagnostics': None, 'error': None}
    try:
        data = inputs['s_params']
        f = np.asarray(data['f_hz'], dtype=float)
        raw_s = data['s']
        s = (np.asarray(raw_s['real'], dtype=float) + 1j * np.asarray(raw_s['imag'], dtype=float)
             if isinstance(raw_s, dict) else np.asarray(raw_s, dtype=complex))
        if (f.ndim != 1 or len(f) < 2 or s.shape != (len(f), 2, 2)
                or not np.isfinite(f).all() or np.any(f <= 0) or np.any(np.diff(f) <= 0)
                or not np.isfinite(s).all()):
            raise ValueError('Ожидаются возрастающие положительные частоты и конечные S формы (F, 2, 2)')
        band = passport['band_hz']
        if len(band) != 2 or not (0 < band[0] < band[1]):
            raise ValueError('Некорректная полоса в паспорте')
        topology = inputs.get('topology_id')
        source = inputs.get('source')
        if topology is None or source is None:
            checks[0] = _check('conditions', reason='Не указаны topology_id или source')
            result['error'] = {'code': 'applicability_unknown', 'message': checks[0]['details']['reason']}
            return result
        reasons = []
        if topology != passport['topology']['id']:
            reasons.append('Топология не поддерживается')
        if source not in passport['input_sources']:
            reasons.append('Источник не поддерживается')
        if (f[0] > band[0] + FREQUENCY_TOLERANCE_HZ
                or f[-1] < band[1] - FREQUENCY_TOLERANCE_HZ):
            reasons.append('Частотная сетка не покрывает полосу паспорта')
        checks[0] = _check('conditions', 'fail' if reasons else 'pass',
                           reason='; '.join(reasons) if reasons else 'Топология, источник и покрытие полосы соответствуют паспорту')
        if reasons:
            result['trust'] = {'status': 'red', 'reason': checks[0]['details']['reason']}
            result['error'] = {'code': 'incompatible_model', 'message': checks[0]['details']['reason']}
            return result
        service = InferenceService(checkpoint=config.get('checkpoint'), bounds=config.get('bounds'),
                                   method_options=config.get('method_options'), source=source)
        response = service.infer_arrays(f, s, method=config.get('method', 'cnn'))
        result['method'] = response['method']
        if response['status'] != 'ok':
            result['error'] = response['error']
            return result
        ranges = passport.get('param_ranges')

        def range_check(output):
            if not ranges:
                return _check('ranges', reason='Диапазоны параметров не заданы')
            m, q = np.asarray(output['M']), output['Q']
            names = [(f'M{i+1}_{j+1}', float(m[i, j])) for i, j in POSITIONS] + [('Q', q)]
            missing = [name for name, _ in names if name not in ranges]
            outside = [name for name, value in names if name in ranges and
                       not (ranges[name][0] <= value <= ranges[name][1])]
            status = 'fail' if outside else 'unknown' if missing else 'pass'
            return _check('ranges', status, len(outside), 0,
                          'Предварительные диапазоны синтетического обучения' +
                          (': вне диапазона ' + ', '.join(outside) if outside else ': параметры внутри диапазонов'),
                          out_of_range=outside, missing_ranges=missing)

        output = response['result']
        checks[1] = range_check(output)
        refinement = None
        if checks[1]['status'] == 'fail' and config.get('method', 'cnn') == 'cnn' and config.get('bounds') is not None:
            initial_check = checks[1]
            refined = service.infer_arrays(f, s, method='cnn_trf')
            refinement = {'initial_ranges': initial_check, 'status': refined['status'], 'error': refined['error']}
            if refined['status'] == 'ok':
                response = refined
                output = response['result']
                checks[1] = range_check(output)
                result['method'] = response['method']
        recon = response['validation']['response_rmse']
        limit = passport.get('thresholds', {}).get('reconstruction_complex_rmse')
        if limit is not None and (not np.isfinite(limit) or limit < 0):
            raise ValueError('Некорректный порог восстановления в паспорте')
        checks[2] = _check('reconstruction', 'unknown' if limit is None else
                           ('pass' if recon <= limit else 'fail'), recon, limit,
                           (f'Комплексный RMSE S11, S21, S22: {recon:.6g}; '
                            + (f'предварительный порог {limit:.6g}' if limit is not None else 'порог не задан')))
        stability = passport.get('thresholds', {}).get('stability')
        if stability is None:
            checks[3] = _check('stability', reason='Уровень возмущений и пороги устойчивости не заданы')
        else:
            noise_level = float(stability['noise_level'])
            m_limit = float(stability['max_group_mae'])
            q_limit = float(stability['max_q_relative_change'])
            samples = int(stability['samples'])
            if not all(np.isfinite(v) and v > 0 for v in (noise_level, m_limit, q_limit)) or samples < 1:
                raise ValueError('Некорректные настройки проверки устойчивости в паспорте')
            rng = np.random.default_rng(int(stability.get('seed', 42)))
            m_errors, q_errors = [], []
            for _ in range(samples):
                noise = noise_level * (rng.standard_normal(s.shape) + 1j * rng.standard_normal(s.shape)) / np.sqrt(2)
                retry = service.infer_arrays(f, s + noise, method=config.get('method', 'cnn'))
                if retry['status'] != 'ok':
                    checks[3] = _check('stability', reason='Повторный расчёт с возмущением не завершён',
                                       error=retry.get('error'))
                    break
                perturbed = retry['result']
                m_errors.append(max(matrix_group_errors(output['M'], perturbed['M']).values()))
                q_errors.append(abs(float(perturbed['Q']) - float(output['Q'])) / float(output['Q']))
            else:
                m_change, q_change = max(m_errors), max(q_errors)
                checks[3] = _check('stability', 'pass' if m_change <= m_limit and q_change <= q_limit else 'fail',
                                   m_change, m_limit,
                                   f'Предварительная проверка: шум {noise_level:g}, изменение M {m_change:.6g} '
                                   f'(порог {m_limit:g}), Q {q_change * 100:.3g}% (порог {q_limit * 100:g}%)',
                                   q_relative_change=q_change, q_threshold=q_limit,
                                   noise_level=noise_level, samples=samples)
        statuses = [item['status'] for item in checks]
        if statuses[0] == 'fail' or statuses[2] == 'fail':
            trust, reason = 'red', 'Не пройдена проверка применимости или восстановления'
        elif 'unknown' in statuses:
            trust, reason = 'unknown', 'Не все проверки выполнены или откалиброваны'
        elif statuses[1] == 'fail' or statuses[3] == 'fail':
            trust, reason = 'yellow', 'Не пройдена проверка диапазонов или устойчивости'
        else:
            trust, reason = 'green', 'Все четыре проверки пройдены'
        if (passport.get('calibration') or {}).get('status') == 'experimental':
            reason += '; предварительные критерии, инженерная калибровка не проводилась'
        if refinement is not None:
            response['diagnostics']['automatic_refinement'] = refinement
        pred = output['s_reconstructed']
        reconstructed = np.asarray(pred['real']) + 1j * np.asarray(pred['imag'])
        idx = ([0, 1, 1], [0, 0, 1])
        mag_mae = float(np.mean(np.abs(np.abs(reconstructed[:, idx[0], idx[1]]) - np.abs(s[:, idx[0], idx[1]]))))
        result.update(status='ok', coupling_matrix={'M': output['M'], 'Q': output['Q']},
                      s_params={'f_hz': output['frequencies_hz'], 'observed': output['s_observed'],
                                'reconstructed': pred},
                      trust={'status': trust, 'reason': reason},
                      metrics={'complex_rmse': recon, 'mag_mae': mag_mae,
                               'time_ms': response['diagnostics']['duration_seconds'] * 1000},
                      provenance=response['provenance'], diagnostics=response['diagnostics'], error=None)
        json.dumps(result, allow_nan=False)
    except (ValueError, TypeError, KeyError, IndexError) as exc:
        result.update(status='error', coupling_matrix=None, s_params=None, metrics=None,
                      error={'code': 'invalid_input', 'message': str(exc)})
    return result


def load_passport():
    """Загрузить черновик паспорта; принятие модели выполняет ядро."""
    return json.loads(Path(__file__).with_name('passport.json').read_text(encoding='utf-8'))
