"""Однофайловый интерфейс исследовательских методов M0, M1 и M2."""

from functools import lru_cache
import hashlib
import json
from pathlib import Path

import jax
import numpy as np

jax.config.update('jax_enable_x64', True)

from . import models, physics  # noqa: E402


@lru_cache(maxsize=4)
def _predictor(checkpoint, digest):
    model = models.CNN()
    params = models.load_params(checkpoint)
    return jax.jit(lambda x: model.apply(params, x))


def extract(f, s, *, method, checkpoint=None, source=None):
    """Вернуть M, Q и диагностику для частот в Гц и S формы (F, 2, 2)."""
    f = np.asarray(f, dtype=float)
    s3 = np.asarray(s)[:, [0, 1, 1], [0, 0, 1]]
    if method in ('jax_m0', 'jax_m0h', 'jax_m0hs'):
        z = np.zeros((1, 30))
    else:
        if checkpoint is None:
            raise ValueError('Для JAX CNN необходим checkpoint .npz')
        if f[0] > models.F_SYNTH[0] + 1 or f[-1] < models.F_SYNTH[-1] - 1:
            raise ValueError('Частотная сетка не покрывает сетку обучения CNN')
        s0 = s3 / physics.port_d2(physics.omega(f))[:, None]
        interpolated = np.stack([
            np.interp(models.F_SYNTH, f, s0[:, c].real)
            + 1j * np.interp(models.F_SYNTH, f, s0[:, c].imag)
            for c in range(3)
        ], axis=-1)
        x = np.concatenate([interpolated.real, interpolated.imag], axis=-1)[None].astype(np.float32)
        digest = hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()
        z = np.asarray(_predictor(str(checkpoint), digest)(x), dtype=float)
    sse = None
    details = {}
    om = physics.omega(f)
    observed = s3[None]
    weights = Path(checkpoint).parent if checkpoint is not None else None
    if method == 'jax_m3':
        if source not in ('synthetic', 'cst'):
            raise ValueError('Для M3 укажите источник synthetic или cst')
        predictions = [z]
        for seed in (1, 2):
            path = weights / f'cnn_seed{seed}.npz'
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            predictions.append(np.asarray(_predictor(str(path), digest)(x), dtype=float))
        mean = np.mean(predictions, axis=0)
        sigma_z = np.asarray(json.loads((weights / 'sigma_z.json').read_text())['sigma_z'])
        sigma_s = json.loads((weights / 'sigma_s.json').read_text())['synth' if source == 'synthetic' else 'em']
        prior = np.sqrt(sigma_s) / sigma_z
        candidates = [physics.lm_batch(initial, observed, om, 200, mu=mean, prior_w=prior)
                      for initial in predictions + [mean]]
        chosen = int(np.argmin([item[1][0] for item in candidates]))
        z, losses = candidates[chosen]
        sse = float(losses[0])
        details['selected_start'] = chosen
    elif method == 'jax_m2a':
        z, losses = physics.adam_batch(z, observed, om)
        sse = float(losses[0])
    elif method in ('jax_q', 'jax_qc', 'jax_qh', 'jax_qch', 'jax_qhs', 'jax_qchs'):
        from . import quantum
        import jax.numpy as jnp
        kind = 'classic' if method in ('jax_qc', 'jax_qch', 'jax_qchs') else 'quantum'
        with np.load(weights / 'q_heads.npz') as heads:
            params = {k.split('/', 1)[1]: jnp.asarray(heads[k]) for k in heads if k.startswith(kind + '/')}
        if not params:
            raise ValueError('Веса выбранной головы не найдены')
        z = np.asarray(quantum.predict(kind, params, jnp.asarray(z, jnp.float32)), dtype=float)
    if method == 'jax_qfilter':
        from .quantum_filter_fit import lm_circuit
        z, losses = lm_circuit(z, observed, om)
        sse = float(losses[0])
    elif method in ('jax_m4', 'jax_m0h', 'jax_qh', 'jax_qch', 'jax_m4s', 'jax_m0hs', 'jax_qhs', 'jax_qchs'):
        from .homotopy import lm_homotopy
        initial = z
        z, losses = lm_homotopy(initial, observed, om)
        sse = float(losses[0])
        if method.endswith('s'):
            z_lm, losses_lm = physics.lm_batch(initial, observed, om, n_iter=200)
            hom_valid = np.isfinite(sse) and np.isfinite(z).all()
            lm_valid = np.isfinite(losses_lm[0]) and np.isfinite(z_lm).all()
            if lm_valid and (not hom_valid or float(losses_lm[0]) <= sse):
                z, sse = z_lm, float(losses_lm[0])
                details['selected'] = 'lm'
            else:
                details['selected'] = 'homotopy'
    elif method in ('jax_m0', 'jax_m2', 'jax_q', 'jax_qc'):
        z, losses = physics.lm_batch(z, observed, om, n_iter=200)
        sse = float(losses[0])
    values, q = physics.z_to_params(z[0])
    details['residual_sse'] = sse
    return physics.to_matrix(values), float(q), details
