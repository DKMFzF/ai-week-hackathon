"""Прямая модель фильтра и пакетный Левенберг–Марквардт на JAX.

Параметры нормированы: z (30,) — 29 элементов M в порядке ref.POSITIONS и Q.
z ∈ [-1, 1] покрывает диапазоны синтетического набора (проверено по меткам train).
Точность (float32/float64) задаёт вызывающий код через jax_enable_x64.
"""
import functools
import numpy as np
import jax
import jax.numpy as jnp
from docs import case02_reference as ref

FBW = ref.BW_HZ / ref.F0_HZ
_M0 = ref.nominal_matrix()
CENTER = np.array([_M0[i, j] for i, j in ref.POSITIONS])            # диагональ номинала = 0
HALF = np.r_[[1.2] * 12, [0.1] * 11, [0.01] * 4, [0.1] * 2]          # полуширины диапазонов синтетики
Q_REF, Q_LOGSCALE = 6500.0, 0.15                                     # Q = Q_REF*exp(Q_LOGSCALE*z): всегда > 0
GROUPS = {'diag': slice(0, 12), 'near': slice(12, 23), 'cross': slice(23, 27), 'ports': slice(27, 29), 'Q': slice(29, 30)}
_RR = np.array([(i, j) for i, j in ref.POSITIONS[:27]])              # элементы блока резонаторов


def omega(f_hz):
    return (f_hz / ref.F0_HZ - ref.F0_HZ / f_hz) / FBW


def port_d2(om):
    """d² входного/выходного участков (одинаковые для обоих портов)."""
    return np.exp(-2 * (ref.ETA_A * om + ref.ETA_B) - 2j * (ref.PHASE_A * om + ref.PHASE_B))


def z_to_params(z):
    z = np.asarray(z, dtype=np.float64)
    return CENTER + HALF * z[..., :29], Q_REF * np.exp(Q_LOGSCALE * z[..., 29])


def params_to_z(x29, q):
    return np.concatenate([(np.asarray(x29) - CENTER) / HALF, (np.log(np.asarray(q) / Q_REF) / Q_LOGSCALE)[..., None]], -1)


def to_matrix(x29):
    m = np.zeros((14, 14))
    for (i, j), v in zip(ref.POSITIONS, x29):
        m[i, j] = m[j, i] = v
    return m


def s0_response(z, om):
    """S11, S21, S22 без участков портов: (F, 3) complex. Через собственный базис блока резонаторов."""
    x = jnp.asarray(CENTER, z.dtype) + jnp.asarray(HALF, z.dtype) * z[:29]
    q = Q_REF * jnp.exp(Q_LOGSCALE * z[29])
    m = jnp.zeros((12, 12), z.dtype).at[_RR[:, 0], _RR[:, 1]].set(x[:27])
    m = m + jnp.triu(m, 1).T
    lam, v = jnp.linalg.eigh(m)
    w = jnp.stack([v[0] * x[27], v[11] * x[28]])                     # связи портов в собственном базисе
    g = 1.0 / (1.0 / (q * FBW) + 1j * (om[:, None] - lam[None, :]))  # (F, 12)
    y = jnp.einsum('ak,fk,bk->fab', w, g, w)                         # (F, 2, 2)
    det = (1 + y[:, 0, 0]) * (1 + y[:, 1, 1]) - y[:, 0, 1] * y[:, 1, 0]
    return jnp.stack([1 - 2 * (1 + y[:, 1, 1]) / det, -2 * y[:, 1, 0] / det, 1 - 2 * (1 + y[:, 0, 0]) / det], -1)


def response(z, om):
    """S11, S21, S22 с участками портов: (F, 3) complex — как в файлах."""
    d2 = jnp.exp(-2 * (ref.ETA_A * om + ref.ETA_B) - 2j * (ref.PHASE_A * om + ref.PHASE_B))   # = port_d2, но трассируемо
    return s0_response(z, om) * d2[:, None]


def full_s(z, f_hz):
    """(F, 2, 2) через эталонный ref.forward_s — для итоговых метрик."""
    x, q = z_to_params(z)
    return ref.forward_s(f_hz, to_matrix(x), float(q))


Z_MAX = 2.0   # коробка для оптимизаторов: обучающий диапазон |z|<=1 с запасом; без неё LM уходит в бесконечность по плоским направлениям


def _lm_one(z0, s3, mu, pw, om, n_iter):
    def res(z):
        r = (response(z, om) - s3).ravel()
        return jnp.concatenate([r.real, r.imag, pw * (z - mu)])     # pw = 0 -> без априора
    n_data = 2 * s3.size

    def step(carry, _):
        z, lam, cost = carry
        r, jac = res(z), jax.jacfwd(res)(z)
        h, g = jac.T @ jac, jac.T @ r
        dz = jnp.linalg.solve(h + lam * (jnp.diag(jnp.diag(h)) + 1e-12 * jnp.eye(30)), -g)
        zn = jnp.clip(z + dz, -Z_MAX, Z_MAX)                       # проекция на коробку
        rn = res(zn)
        cn = rn @ rn
        ok = jnp.isfinite(cn) & (cn < cost)
        return (jnp.where(ok, zn, z), jnp.clip(jnp.where(ok, lam / 3, lam * 2), 1e-9, 1e9), jnp.where(ok, cn, cost)), None

    z0 = jnp.clip(z0, -Z_MAX, Z_MAX)
    r0 = res(z0)
    (z, _, _), _ = jax.lax.scan(step, (z0, 1e-3, r0 @ r0), None, length=n_iter)
    rd = res(z)[:n_data]
    return z, rd @ rd                                                 # невязка только по данным


@functools.lru_cache(None)
def _lm_fn(n_iter):
    """Одна компиляция на число итераций и форму входа (раньше — заново на каждый пакет)."""
    return jax.jit(jax.vmap(lambda a, b, c, d, o: _lm_one(a, b, c, d, o, n_iter), in_axes=(0, 0, 0, 0, None)))


def lm_batch(z0, s3, om, n_iter=150, mu=None, prior_w=None):
    """Пакетный LM. z0 (N,30), s3 (N,F,3) complex. Возвращает z (N,30) и SSE по данным (N,)."""
    mu = z0 if mu is None else mu
    pw = jnp.zeros_like(z0) if prior_w is None else jnp.broadcast_to(prior_w, z0.shape)
    z, sse = _lm_fn(n_iter)(jnp.asarray(z0), jnp.asarray(s3), jnp.asarray(mu), jnp.asarray(pw), jnp.asarray(om))
    return np.asarray(z), np.asarray(sse)


def adam_batch(z0, s3, om, steps=2000, lr=0.02):
    """Уточнение Adam по той же невязке (как прямая оптимизация в статье 2026). Бюджет ~ как у LM."""
    import optax
    tx = optax.adam(lr)

    def one(z, s):
        loss = lambda zz: jnp.sum(jnp.abs(response(zz, om) - s) ** 2)

        def step(c, _):
            z, st = c
            g = jax.grad(loss)(z)
            u, st = tx.update(g, st, z)
            return (jnp.clip(optax.apply_updates(z, u), -Z_MAX, Z_MAX), st), None
        (z, _), _ = jax.lax.scan(step, (z, tx.init(z)), None, length=steps)
        return z, loss(z)
    z, sse = jax.jit(jax.vmap(one))(jnp.asarray(z0), jnp.asarray(s3))
    return np.asarray(z), np.asarray(sse)
