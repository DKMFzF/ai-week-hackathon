"""1D-CNN (как в статье: 5 сверточных блоков по 64 канала + голова 512-512), генератор данных, сохранение весов."""
import numpy as np
import jax
import jax.numpy as jnp
import flax.linen as nn
from . import physics as ph

N_FREQ = 256
F_SYNTH = np.linspace(12.627912e9, 12.832914e9, N_FREQ)   # сетка синтетики (совпадает с dataset_info.json)
OM_SYNTH = ph.omega(F_SYNTH)
Q_MIN, Q_MAX = 5500.0, 7500.0


class CNN(nn.Module):
    @nn.compact
    def __call__(self, x, return_emb=False):                 # x: (B, 256, 6)
        for _ in range(5):
            x = nn.gelu(nn.Conv(64, (5,))(x))
            x = nn.gelu(nn.Conv(64, (5,))(x))
            x = nn.max_pool(x, (2,), (2,))
        x = x.reshape(x.shape[0], -1)                         # 8 * 64 = 512
        x = nn.gelu(nn.Dense(512)(x))
        emb = nn.gelu(nn.Dense(512)(x))
        out = nn.Dense(30)(emb)
        return (out, emb) if return_emb else out


def features(s3_0):
    """S11, S21, S22 без участков портов (B, F, 3) complex -> (B, F, 6) float32."""
    s3_0 = np.asarray(s3_0) if not isinstance(s3_0, jax.Array) else s3_0
    return jnp.concatenate([s3_0.real, s3_0.imag], -1).astype(jnp.float32)


def sample_z(key, n):
    """Равномерно в диапазонах синтетики (как LHS-набор организатора): z_M ~ U[-1,1], Q ~ U[5500,7500]."""
    k1, k2 = jax.random.split(key)
    zm = jax.random.uniform(k1, (n, 29), minval=-1.0, maxval=1.0)
    q = jax.random.uniform(k2, (n,), minval=Q_MIN, maxval=Q_MAX)
    return jnp.concatenate([zm, (jnp.log(q / ph.Q_REF) / ph.Q_LOGSCALE)[:, None]], 1)


def make_batch(key, n):
    z = sample_z(key, n)
    om = jnp.asarray(OM_SYNTH, jnp.float32)
    s0 = jax.vmap(lambda zz: ph.s0_response(zz, om))(z.astype(jnp.float32))
    return features(s0), z.astype(jnp.float32)


def save_params(path, params):
    flat = {'/'.join(str(getattr(k, 'key', k)) for k in kp): np.asarray(v)
            for kp, v in jax.tree_util.tree_flatten_with_path(params)[0]}
    np.savez(path, **flat)


def load_params(path):
    tree = {}
    for key, v in np.load(path).items():
        node = tree
        *parents, leaf = key.split('/')
        for p in parents:
            node = node.setdefault(p, {})
        node[leaf] = jnp.asarray(v)
    return tree
