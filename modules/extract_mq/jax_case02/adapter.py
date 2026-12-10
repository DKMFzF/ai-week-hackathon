"""Однофайловый интерфейс исследовательских методов M0, M1 и M2."""

from functools import lru_cache
import hashlib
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


def extract(f, s, *, method, checkpoint=None):
    """Вернуть M, Q и диагностику для частот в Гц и S формы (F, 2, 2)."""
    f = np.asarray(f, dtype=float)
    s3 = np.asarray(s)[:, [0, 1, 1], [0, 0, 1]]
    if method == 'jax_m0':
        z = np.zeros((1, 30))
    else:
        if checkpoint is None:
            raise ValueError('Для JAX CNN необходим checkpoint .npz')
        if f[0] > models.F_SYNTH[0] or f[-1] < models.F_SYNTH[-1]:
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
    if method in ('jax_m0', 'jax_m2'):
        z, losses = physics.lm_batch(z, s3[None], physics.omega(f), n_iter=200)
        sse = float(losses[0])
    values, q = physics.z_to_params(z[0])
    return physics.to_matrix(values), float(q), {'residual_sse': sse, 'lm_iterations': 0 if method == 'jax_m1' else 200}
