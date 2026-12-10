"""Подбор параметров через квантовую модель фильтра."""
import jax
import jax.numpy as jnp
import numpy as np
from . import physics as ph, quantum_filter as qf

def lm_circuit(z0, s3, om, dt_=0.02, n_iter=200):
    """Тот же LM, что ph.lm_batch (проекция на |z| <= Z_MAX), но прямая модель — квантовая схема."""
    def one(z0, s):
        def res(z):
            r = (qf.circuit_response(z, om, dt_) - s).ravel()
            return jnp.concatenate([r.real, r.imag])

        def step(c, _):
            z, lam, cost = c
            r, jac = res(z), jax.jacfwd(res)(z)
            h, g = jac.T @ jac, jac.T @ r
            dz = jnp.linalg.solve(h + lam * (jnp.diag(jnp.diag(h)) + 1e-12 * jnp.eye(30)), -g)
            zn = jnp.clip(z + dz, -ph.Z_MAX, ph.Z_MAX)
            rn = res(zn); cn = rn @ rn
            ok = jnp.isfinite(cn) & (cn < cost)
            return (jnp.where(ok, zn, z), jnp.clip(jnp.where(ok, lam / 3, lam * 2), 1e-9, 1e9), jnp.where(ok, cn, cost)), None
        z0 = jnp.clip(z0, -ph.Z_MAX, ph.Z_MAX); r0 = res(z0)
        (z, _, c), _ = jax.lax.scan(step, (z0, 1e-3, r0 @ r0), None, length=n_iter)
        return z, c
    fn = jax.jit(jax.vmap(one))
    out = [fn(jnp.asarray(z0[i:i + 1]), jnp.asarray(s3[i:i + 1])) for i in range(0, len(z0), 1)]
    return np.concatenate([np.asarray(o[0]) for o in out]), np.concatenate([np.asarray(o[1]) for o in out])

