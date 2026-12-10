"""Единый интерфейс ML-инференса для загрузки S2P бэкендом."""

import hashlib
import json
from pathlib import Path
import tempfile
import time

import numpy as np

from apps.service.test.case02 import Extractor
from apps.service.evolution import search
from apps.service.local_adaptation import adapt
from apps.service.multistart import multistart
from apps.service.refinement import refine
from docs.case02_reference import forward_s, read_s2p, validate_parameters


class MethodFailure(Exception):
    """Метод не смог получить допустимое решение."""


def _digest(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def _validation(input_status='unknown', parameter_status='unknown', rmse=None, range_status='unknown'):
    return {'input': input_status, 'parameters': parameter_status, 'response_rmse': rmse,
            'confidence': 'unknown', 'checks': {
                'conditions': {'status': 'unknown', 'reason': 'Топология входного изделия не подтверждена'},
                'range': {'status': range_status,
                          'reason': 'Покрытие сетки CNN проверено' if range_status == 'pass'
                                    else 'Паспорт диапазонов метода не задан'},
                'response': {'status': 'unknown', 'reason': 'Порог невязки не откалиброван'},
                'stability': {'status': 'unknown', 'reason': 'Порог устойчивости не откалиброван'},
            }}


class InferenceService:
    """Настройки методов создаются бэкендом; вход каждого запроса — байты S2P."""

    def __init__(self, checkpoint=None, bounds=None, *, methods=None, method_options=None, source=None):
        self.checkpoint = Path(checkpoint) if checkpoint is not None else None
        self.bounds = bounds
        self.source = source
        self.methods = {'cnn': self._cnn, 'trf': self._trf, 'cnn_trf': self._cnn_trf,
                        'de': self._de, 'de_nominal': self._de_nominal,
                        'de_trf': self._de_trf, 'de_trf_nominal': self._de_trf_nominal,
                        'cnn_local': self._cnn_local, 'cnn_trf_upload': self._cnn_trf_upload,
                        'jax_m0': self._jax_m0, 'jax_m1': self._jax_m1, 'jax_m2': self._jax_m2}
        for name in ('jax_m2a', 'jax_m3', 'jax_m4', 'jax_m4s', 'jax_m0h', 'jax_m0hs', 'jax_q', 'jax_qc', 'jax_qh', 'jax_qch', 'jax_qhs', 'jax_qchs', 'jax_qfilter'):
            self.methods[name] = lambda f, s, name=name: self._jax_extract(f, s, name)
        if methods:
            if self.methods.keys() & methods.keys():
                raise ValueError('Нельзя заменить встроенный метод пользовательским')
            self.methods.update(methods)
        self.method_options = {
            'trf': {'starts': 3, 'seed': 42, 'max_nfev': 100},
            'cnn_trf': {'max_nfev': 100},
            'de': {'seed': 42, 'maxiter': 20, 'popsize': 2, 'max_nfev': 100},
            'de_nominal': {'seed': 42, 'maxiter': 20, 'popsize': 2, 'max_nfev': 100},
            'de_trf': {'seed': 42, 'maxiter': 2, 'popsize': 2, 'max_nfev': 100},
            'de_trf_nominal': {'seed': 42, 'maxiter': 2, 'popsize': 2, 'max_nfev': 100},
            'cnn_local': {'seed': 42, 'rounds': 2, 'synthetic_count': 64, 'steps': 20,
                          'radius': 0.05, 'learning_rate': 0.0001},
        }
        for name, options in (method_options or {}).items():
            if name not in self.method_options or not isinstance(options, dict) or set(options) - self.method_options[name].keys():
                raise ValueError(f'Некорректные настройки метода: {name}')
            json.dumps(options, allow_nan=False)
            self.method_options[name].update(options)

    def _extractor(self):
        if self.checkpoint is None:
            raise ValueError('Для метода требуется checkpoint')
        return Extractor(self.checkpoint)

    def _bounds(self):
        if self.bounds is None:
            raise ValueError('Для метода требуются границы M и log(Q)')
        lower, upper = self.bounds
        return np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)

    def _cnn(self, f, s):
        result = self._extractor().extract(f, s)
        return result['M'], result['Q'], {}

    def _jax_extract(self, f, s, method):
        from modules.extract_mq.jax_case02.adapter import extract
        return extract(f, s, method=method, checkpoint=self.checkpoint, source=self.source)

    def _jax_m0(self, f, s):
        return self._jax_extract(f, s, 'jax_m0')

    def _jax_m1(self, f, s):
        return self._jax_extract(f, s, 'jax_m1')

    def _jax_m2(self, f, s):
        return self._jax_extract(f, s, 'jax_m2')

    def _trf(self, f, s):
        lower, upper = self._bounds()
        result = multistart(f, s, lower, upper, **self.method_options.get('trf', {}))
        if result['best'] is None:
            raise MethodFailure('TRF не сошёлся ни с одной начальной точки')
        return result['best']['M'], result['best']['Q'], {'attempts': result['attempts']}

    def _cnn_trf(self, f, s):
        initial = self._extractor().extract(f, s)
        lower, upper = self._bounds()
        result = refine(f, s, initial['M'], initial['Q'], lower, upper,
                        **self.method_options.get('cnn_trf', {}))
        if not result['success']:
            raise MethodFailure('TRF не сошёлся: ' + result['message'])
        return result['M'], result['Q'], {'optimizer_status': result['status'],
                                          'forward_calls': result['forward_calls']}

    def _cnn_trf_upload(self, f, s):
        from apps.service.site_trf import extract

        if self.checkpoint is None:
            raise ValueError('Для CNN-TRF необходим checkpoint')
        return extract(f, s, self.checkpoint)

    def _evolution(self, f, s, *, name, initialization, refine_after):
        lower, upper = self._bounds()
        result = search(f, s, lower, upper, initialization=initialization,
                        refine_after=refine_after, **self.method_options[name])
        de = result['de']
        if refine_after and not result['trf']['success']:
            raise MethodFailure('TRF не сошёлся: ' + result['trf']['message'])
        selected = result['trf'] if refine_after else de
        return selected['M'], selected['Q'], {
            'de_converged': de['success'], 'de_message': de['message'],
            'de_complex_rmse': de['complex_rmse'], 'de_forward_calls': de['forward_calls'],
            'de_seconds': de['seconds'], 'de_candidate': {'M': de['M'].tolist(), 'Q': de['Q']},
            'forward_calls': result['total_forward_calls'], 'initialization': initialization,
            'trf_status': result['trf']['status'] if refine_after else None,
            'trf_seconds': result['trf']['seconds'] if refine_after else None}

    def _de(self, f, s):
        return self._evolution(f, s, name='de', initialization='random', refine_after=False)

    def _de_nominal(self, f, s):
        return self._evolution(f, s, name='de_nominal', initialization='nominal', refine_after=False)

    def _de_trf(self, f, s):
        return self._evolution(f, s, name='de_trf', initialization='random', refine_after=True)

    def _de_trf_nominal(self, f, s):
        return self._evolution(f, s, name='de_trf_nominal', initialization='nominal', refine_after=True)

    def _cnn_local(self, f, s):
        lower, upper = self._bounds()
        result = adapt(self._extractor(), f, s, lower, upper, **self.method_options.get('cnn_local', {}))
        return result['result']['M'], result['result']['Q'], {'rounds': result['history']}

    def infer_bytes(self, content, *, method='cnn', filename='input.s2p'):
        """Вернуть JSON-совместимый ответ; методы не получают метки из файла."""
        envelope = {'schema_version': '1.0', 'status': 'error',
                    'method': {'name': method, 'version': None}, 'result': None,
                    'validation': _validation(),
                    'provenance': None, 'diagnostics': None, 'error': None}
        if not isinstance(method, str) or method not in self.methods:
            envelope['method']['name'] = method if isinstance(method, str) else None
            envelope['error'] = {'code': 'unsupported_method', 'message': 'Неизвестный метод извлечения'}
            return envelope
        if not isinstance(content, bytes) or not content or not isinstance(filename, str) or not filename.lower().endswith('.s2p'):
            envelope['error'] = {'code': 'invalid_input', 'message': 'Нужен непустой файл .s2p'}
            envelope['validation']['input'] = 'fail'
            return envelope
        try:
            with tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'input.s2p'
                path.write_bytes(content)
                frequencies, s = read_s2p(path)
            if (frequencies.ndim != 1 or len(frequencies) < 2 or s.shape != (len(frequencies), 2, 2)
                    or not np.isfinite(frequencies).all() or np.any(frequencies <= 0)
                    or np.any(np.diff(frequencies) <= 0) or not np.isfinite(s).all()):
                raise ValueError('Нужны возрастающие частоты в Гц и конечные S двухпортового устройства')
        except Exception as exc:
            envelope['validation']['input'] = 'fail'
            envelope['error'] = {'code': 'invalid_input', 'message': str(exc)}
            return envelope
        return self.infer_arrays(frequencies, s, method=method, input_sha256=hashlib.sha256(content).hexdigest())

    def infer_arrays(self, frequencies, s, *, method='cnn', input_sha256=None):
        """Инференс по уже прочитанным частотам и комплексным S."""
        envelope = {'schema_version': '1.0', 'status': 'error',
                    'method': {'name': method if isinstance(method, str) else None, 'version': None},
                    'result': None, 'validation': _validation(),
                    'provenance': None, 'diagnostics': None, 'error': None}
        if not isinstance(method, str) or method not in self.methods:
            envelope['error'] = {'code': 'unsupported_method', 'message': 'Неизвестный метод извлечения'}
            return envelope
        try:
            frequencies = np.asarray(frequencies, dtype=float)
            s = np.asarray(s, dtype=complex)
            if (frequencies.ndim != 1 or len(frequencies) < 2 or s.shape != (len(frequencies), 2, 2)
                    or not np.isfinite(frequencies).all() or np.any(frequencies <= 0)
                    or np.any(np.diff(frequencies) <= 0) or not np.isfinite(s).all()):
                raise ValueError('Нужны возрастающие частоты в Гц и конечные S двухпортового устройства')
        except (ValueError, TypeError) as exc:
            envelope['validation']['input'] = 'fail'
            envelope['error'] = {'code': 'invalid_input', 'message': str(exc)}
            return envelope
        envelope['validation']['input'] = 'pass'
        try:
            uses_model = method in ('cnn', 'cnn_trf', 'cnn_trf_upload', 'cnn_local') or (method.startswith('jax_') and method not in ('jax_m0', 'jax_m0h', 'jax_m0hs'))
            model_hash = _digest(self.checkpoint) if uses_model and self.checkpoint is not None else None
            envelope['method']['version'] = f'sha256:{model_hash}' if model_hash else '1.0'
            bounds_hash = None
            if method in ('trf', 'cnn_trf', 'de', 'de_nominal', 'de_trf', 'de_trf_nominal', 'cnn_local'):
                lower, upper = self._bounds()
                bounds_hash = hashlib.sha256(json.dumps(
                    [lower.tolist(), upper.tolist()], allow_nan=False, separators=(',', ':')).encode()).hexdigest()
            extra_files = []
            if method == 'jax_m3' and self.checkpoint is not None:
                extra_files = ['cnn_seed1.npz', 'cnn_seed2.npz', 'sigma_z.json', 'sigma_s.json']
            elif method in ('jax_q', 'jax_qc', 'jax_qh', 'jax_qch', 'jax_qhs', 'jax_qchs') and self.checkpoint is not None:
                extra_files = ['q_heads.npz']
            artifact_hashes = {name: _digest(self.checkpoint.parent / name) for name in extra_files}
            start = time.perf_counter()
            matrix, q, diagnostics = self.methods[method](frequencies, s)
            if model_hash and model_hash != _digest(self.checkpoint):
                raise MethodFailure('Веса изменились во время расчёта')
            if any(_digest(self.checkpoint.parent / name) != digest for name, digest in artifact_hashes.items()):
                raise MethodFailure('Артефакты метода изменились во время расчёта')
            if artifact_hashes:
                diagnostics['artifact_sha256'] = artifact_hashes
            validate_parameters(matrix, q)
            reconstructed = forward_s(frequencies, matrix, q)
            if not np.isfinite(reconstructed).all():
                raise ValueError('Восстановленные S содержат NaN или Inf')
            delta = reconstructed[:, [0, 1, 1], [0, 0, 1]] - s[:, [0, 1, 1], [0, 0, 1]]
            error = float(np.sqrt(np.mean(np.abs(delta) ** 2)))
            result = {'M': np.asarray(matrix).tolist(), 'Q': float(q),
                      'frequencies_hz': frequencies.tolist(),
                      's_observed': {'real': s.real.tolist(), 'imag': s.imag.tolist()},
                      's_reconstructed': {'real': reconstructed.real.tolist(), 'imag': reconstructed.imag.tolist()}}
            envelope.update({'status': 'ok', 'result': result,
                             'validation': _validation('pass', 'pass', error,
                                                       'pass' if uses_model else 'unknown'),
                             'provenance': {'input_sha256': input_sha256,
                                            'model_sha256': model_hash, 'bounds_sha256': bounds_hash},
                             'diagnostics': {'duration_seconds': time.perf_counter() - start,
                                             'method': diagnostics,
                                             'options': self.method_options.get(method, {})}, 'error': None})
            json.dumps(envelope, allow_nan=False)
        except Exception as exc:
            envelope.update({'status': 'error', 'result': None, 'diagnostics': None,
                             'validation': _validation('pass'),
                             'error': {'code': 'method_failed', 'message': str(exc)}})
        return envelope

    def infer_file(self, path, *, method='cnn'):
        try:
            file = Path(path)
            content = file.read_bytes()
        except OSError as exc:
            return {'schema_version': '1.0', 'status': 'error', 'method': {'name': method, 'version': None},
                    'result': None, 'validation': _validation('fail'),
                    'provenance': None, 'diagnostics': None,
                    'error': {'code': 'invalid_input', 'message': str(exc)}}
        return self.infer_bytes(content, method=method, filename=file.name)
