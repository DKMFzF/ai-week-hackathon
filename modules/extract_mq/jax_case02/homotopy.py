"""Гомотопия по комплексной частоте: LM по данным, сглаженным ядром Пуассона.

S(Ω) аналитична в нижней полуплоскости (полюса в Ω = λ_k + jα), поэтому свёртка вдоль частоты
с лоренцианом ширины β равна S(Ω − jβ) — тому же фильтру с потерями α + β (пониженная Q).
Резонансы расширяются, ландшафт невязки сглаживается. Ядро применяется и к модели, и к данным,
поэтому обрезка полосы не вносит рассогласования. β уменьшается до 0 — последняя стадия = обычный LM.
"""
import jax
import jax.numpy as jnp
import numpy as np
from . import physics as ph

BETAS = (1.0, 0.3, 0.1, 0.0)


def poisson_kernel(om, beta):
    """(F,F): строки — веса свёртки с лоренцианом ширины beta по неравномерной сетке Ω (трапеции)."""
    if beta == 0:
        return np.eye(len(om))
    w = np.gradient(om)                                   # шаг трапеции
    d = om[:, None] - om[None, :]
    k = beta / np.pi / (d ** 2 + beta ** 2) * w[None, :]
    return k                                              # обрезка полосы ±5 даёт отличие от «сниженной Q» до ~0.1 при β=1; на LM не влияет — ядро одинаково для модели и данных


STAGE_ITER = 50          # итераций LM на стадию; 4 стадии = 200, как у M2
MAX_POINTS = 256         # для β > 0 сетка прореживается: шаг ≪ β, полное разрешение не нужно


def _lm_k(z0, s3k, kern, om):
    def res(z):
        r = (kern @ ph.s0_response(z, om) - s3k).ravel()       # без участков портов: s0 ограничена и аналитична
        return jnp.concatenate([r.real, r.imag])

    def step(carry, _):
        z, lam, cost = carry
        r, jac = res(z), jax.jacfwd(res)(z)
        h, g = jac.T @ jac, jac.T @ r
        dz = jnp.linalg.solve(h + lam * (jnp.diag(jnp.diag(h)) + 1e-12 * jnp.eye(30)), -g)
        zn = jnp.clip(z + dz, -ph.Z_MAX, ph.Z_MAX)
        rn = res(zn)
        cn = rn @ rn
        ok = jnp.isfinite(cn) & (cn < cost)
        return (jnp.where(ok, zn, z), jnp.clip(jnp.where(ok, lam / 3, lam * 2), 1e-9, 1e9), jnp.where(ok, cn, cost)), None

    z0 = jnp.clip(z0, -ph.Z_MAX, ph.Z_MAX)
    r0 = res(z0)
    (z, _, _), _ = jax.lax.scan(step, (z0, 1e-3, r0 @ r0), None, length=STAGE_ITER)
    return z


_stage = jax.jit(jax.vmap(_lm_k, in_axes=(0, 0, None, None)))


def lm_homotopy(z0, s3, om, betas=BETAS):
    """z0 (N,30), s3 (N,F,3). Последовательные LM по убывающей β (последняя β = 0 — обычный LM на полной сетке).
    Возвращает z и SSE по исходным данным."""
    om, s3 = np.asarray(om), np.asarray(s3)
    z = np.asarray(z0)
    for b in betas:
        if b == 0:
            return ph.lm_batch(z, s3, om, STAGE_ITER)
        idx = np.unique(np.linspace(0, len(om) - 1, min(len(om), MAX_POINTS)).round().astype(int))
        kern = poisson_kernel(om[idx], b)
        s0 = s3[:, idx] / ph.port_d2(om[idx])[None, :, None]   # фаза портов exp(-2jφΩ) при свёртке размылась бы
        s3k = np.einsum('fg,ngc->nfc', kern, s0)
        z = np.asarray(_stage(jnp.asarray(z), jnp.asarray(s3k), jnp.asarray(kern), jnp.asarray(om[idx])))
    raise ValueError('последняя β должна быть 0')
