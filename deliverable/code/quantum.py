"""Q: квантовая голова (VQC с data re-uploading) против классической с тем же общим числом параметров.

Вход всех голов одинаковый: предсказание замороженной CNN z_cnn (30 чисел) — лучшее линейное сжатие её
эмбеддинга (PCA эмбеддинга без учителя теряет связи и порты: проверено, 32 компоненты -> ошибка связей ~0.4).
Голова — уточнитель: z = z_cnn + readout(блок(z_cnn)); readout нулевой при старте, т.е. старт = M1.

Квантовый блок: 8 кубитов, 4 слоя. Слой l: AngleEmbedding(углы 8l..8l+7, 'X') + один StronglyEntanglingLayer
(data re-uploading: 30 признаков проходят через 8 кубитов за 4 захода). 96 параметров схемы.
Выход: <Z_i> (8) и <Z_i Z_j> (28) = 36 наблюдаемых -> линейный readout 36 -> 30.
Классический блок: tanh-слой 32 -> H, H подобран под то же общее число параметров (~1.2 тыс.).
Контроль «только линейный»: readout 32 -> 30 прямо по углам.
"""
import os
from itertools import combinations
import numpy as np
import jax
import jax.numpy as jnp
import optax

N_QUBITS, N_LAYERS = 8, 4
N_FEAT = N_QUBITS * N_LAYERS                                        # 32 слота под 30 признаков
PAIRS = list(combinations(range(N_QUBITS), 2))                     # 28 пар для <Z_i Z_j>
N_OBS = N_QUBITS + len(PAIRS)                                      # 36
Q_TOTAL = N_LAYERS * N_QUBITS * 3 + (N_OBS + 1) * 30               # 96 + 1110 = 1206
H = round((Q_TOTAL - 30) / (N_FEAT + 1 + 30))                      # 33H + 30H + 30 ≈ 1206 -> H = 19
EPOCHS = int(os.environ.get('CASE02_QEPOCHS', 30))
BATCH, LR = 128, 1e-2

# Схема считается своим симулятором вектора состояния на JAX (PennyLane 0.45 несовместим с JAX 0.12);
# совпадение с PennyLane проверяет check_against_pennylane().


def _apply1(state, u, wire):
    return jnp.moveaxis(jnp.tensordot(u, state, axes=([1], [wire])), 0, wire)


def _cnot(state, c, t):
    s = jnp.moveaxis(state, (c, t), (0, 1))
    s = jnp.stack([s[0], s[1][::-1]])
    return jnp.moveaxis(s, (0, 1), (c, t))


def _rx(a):
    c, s = jnp.cos(a / 2), jnp.sin(a / 2)
    return jnp.array([[c, -1j * s], [-1j * s, c]])


def _rot(phi, theta, omega):                                       # RZ(omega) RY(theta) RZ(phi)
    c, s = jnp.cos(theta / 2), jnp.sin(theta / 2)
    return jnp.array([[jnp.exp(-0.5j * (phi + omega)) * c, -jnp.exp(0.5j * (phi - omega)) * s],
                      [jnp.exp(-0.5j * (phi - omega)) * s, jnp.exp(0.5j * (phi + omega)) * c]])


def _range(l):
    return l % (N_QUBITS - 1) + 1                                  # как ranges по умолчанию в PennyLane


def circuit(x, w):
    """x (N_LAYERS, N_QUBITS) углы, w (N_LAYERS, N_QUBITS, 3). -> (36,): <Z_i>, затем <Z_i Z_j> (i<j)."""
    n = N_QUBITS
    state = jnp.zeros((2,) * n, jnp.complex64).at[(0,) * n].set(1.0)
    for l in range(N_LAYERS):
        for i in range(n):
            state = _apply1(state, _rx(x[l, i]), i)
        for i in range(n):
            state = _apply1(state, _rot(*w[l, i]), i)
        for i in range(n):
            state = _cnot(state, i, (i + _range(l)) % n)
    prob = jnp.abs(state) ** 2
    eig = jnp.array([1.0, -1.0])                                   # собственные значения Z
    sign = lambda i: jnp.reshape(eig, [2 if k == i else 1 for k in range(n)])
    single = [jnp.sum(prob * sign(i)) for i in range(n)]
    pair = [jnp.sum(prob * sign(i) * sign(j)) for i, j in PAIRS]
    return jnp.stack(single + pair)


def check_against_pennylane(seed=0):
    import pennylane as qml
    rng = np.random.default_rng(seed)
    x, w = rng.uniform(0, np.pi, (N_LAYERS, N_QUBITS)), rng.uniform(0, 2 * np.pi, (N_LAYERS, N_QUBITS, 3))
    dev = qml.device('default.qubit', wires=N_QUBITS)

    @qml.qnode(dev)
    def ref_circuit():
        for l in range(N_LAYERS):
            qml.AngleEmbedding(x[l], wires=range(N_QUBITS))
            qml.StronglyEntanglingLayers(w[l:l + 1], wires=range(N_QUBITS), ranges=[_range(l)])
        return ([qml.expval(qml.PauliZ(i)) for i in range(N_QUBITS)]
                + [qml.expval(qml.PauliZ(i) @ qml.PauliZ(j)) for i, j in PAIRS])
    return float(np.abs(np.array(ref_circuit()) - np.asarray(circuit(jnp.asarray(x), jnp.asarray(w)))).max())


def encode(zc):
    """z_cnn (N,30) -> углы (N,32) в [0, pi]: на [0, pi] cos монотонен, знак z сохраняется."""
    a = np.pi / 2 * (jnp.clip(zc, -1, 1) + 1)
    return jnp.pad(a, ((0, 0), (0, N_FEAT - zc.shape[1])), constant_values=np.pi / 2)


def _quantum_block(p, a):
    return jax.vmap(lambda aa: circuit(aa.reshape(N_LAYERS, N_QUBITS), p['w']))(a)


def _classic_block(p, a):
    return jnp.tanh(a @ p['w1'] + p['b1'])


def _linear_block(p, a):
    return a


BLOCKS = {'quantum': _quantum_block, 'classic': _classic_block, 'linear_only': _linear_block}
OUT_DIM = {'quantum': N_OBS, 'classic': H, 'linear_only': N_FEAT}


def init(kind, key):
    k1, k2 = jax.random.split(key)
    p = {'wo': jnp.zeros((OUT_DIM[kind], 30)), 'bo': jnp.zeros(30)}          # старт = предсказание CNN
    if kind == 'quantum':
        p['w'] = jax.random.uniform(k1, (N_LAYERS, N_QUBITS, 3), maxval=2 * np.pi)
    elif kind == 'classic':
        p.update({'w1': jax.random.normal(k2, (N_FEAT, H)) / np.sqrt(N_FEAT), 'b1': jnp.zeros(H)})
    return p


def n_block_params(p):
    return sum(int(np.prod(v.shape)) for k, v in p.items() if k not in ('wo', 'bo'))


def n_params(p):
    return sum(int(np.prod(v.shape)) for v in p.values())


def predict(kind, p, zc):
    return zc + BLOCKS[kind](p, encode(zc)) @ p['wo'] + p['bo']


def train(kind, zc, z, seed=0):
    """zc — предсказания CNN на обучающих примерах, z — истина."""
    p = init(kind, jax.random.PRNGKey(seed)); tx = optax.adam(LR); s = tx.init(p)

    @jax.jit
    def step(p, s, xb, zb):
        l, g = jax.value_and_grad(lambda pp: optax.huber_loss(predict(kind, pp, xb), zb, delta=0.1).mean())(p)
        u, s = tx.update(g, s, p); return optax.apply_updates(p, u), s, l
    rng = np.random.default_rng(seed)
    for _ in range(EPOCHS):
        idx = rng.permutation(len(zc))
        for i in range(0, len(zc) - BATCH + 1, BATCH):
            p, s, _ = step(p, s, zc[idx[i:i + BATCH]], z[idx[i:i + BATCH]])
    return p
