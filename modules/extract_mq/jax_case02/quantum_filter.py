"""Фильтр как квантовая система: матрица связи M = гамильтониан блуждания одной частицы по 12 резонаторам.

Y(Ω) = Rᵀ (α + jΩ − jM)⁻¹ R = ∫₀^∞ e^{−(α+jΩ)t} Rᵀ e^{jMt} R dt, т.е. отклик — преобразование Фурье амплитуд
⟨a|e^{jMt}|b⟩, a, b ∈ {резонатор 1, резонатор 12}. e^{jMt} — эволюция 12 кубитов под XY-гамильтонианом
H = −Σ_{i<j} M_ij (X_iX_j + Y_iY_j)/2 − Σ_i M_ii (1 − Z_i)/2 в секторе с одним возбуждением.

Схема одного шага Δt (Троттер 2-го порядка): XY-гейты по связям (Δt/2) -> фазовые гейты расстроек (Δt) -> XY-гейты
в обратном порядке (Δt/2). XY и фазовые гейты сохраняют число возбуждений, поэтому схема на 2¹² = 4096 амплитуд
точно живёт в 12-мерном подпространстве: full_circuit_amplitudes() это проверяет.
Амплитуды на шагах n: A_n = ⟨a|Uⁿ|b⟩; дискретное Фурье с весами трапеций в замкнутом виде:
Δt Σ_n zⁿ Uⁿ − Δt/2 = Δt (I − zU)⁻¹ − Δt/2,  z = e^{−(α+jΩ)Δt}.
"""
import numpy as np
import jax
import jax.numpy as jnp
from . import physics as ph

N_RES = 12
PAIRS = [tuple(p) for p in ph._RR[12:]]                            # 15 связей (11 соседних + 4 перекрёстные)
DT = 0.05                                                          # шаг Троттера по нормированному времени


def _matrix(z):
    x = jnp.asarray(ph.CENTER, z.dtype) + jnp.asarray(ph.HALF, z.dtype) * z[:29]
    m = jnp.zeros((N_RES, N_RES), z.dtype).at[ph._RR[:, 0], ph._RR[:, 1]].set(x[:27])
    return m + jnp.triu(m, 1).T, x[27], x[28], ph.Q_REF * jnp.exp(ph.Q_LOGSCALE * z[29])


def _xy(m_ij, i, j, theta):
    """XY-гейт exp(i·M_ij·θ·(XX+YY)/2) в подпространстве одного возбуждения: поворот амплитуд (i, j)."""
    c, s = jnp.cos(m_ij * theta), jnp.sin(m_ij * theta)
    g = jnp.eye(N_RES, dtype=jnp.complex128)
    return g.at[i, i].set(c).at[j, j].set(c).at[i, j].set(1j * s).at[j, i].set(1j * s)


def trotter_step(m, dt=DT):
    """12×12 унитарная матрица одного шага схемы (ограничение схемы на сектор одного возбуждения)."""
    half = [_xy(m[i, j], i, j, dt / 2) for i, j in PAIRS]
    u = jnp.diag(jnp.exp(1j * jnp.diag(m) * dt))                   # фазовые гейты расстроек
    for g in reversed(half):
        u = u @ g
    for g in reversed(half):
        u = g @ u
    return u                                                       # G1..Gk D Gk..G1 (палиндром -> 2-й порядок)


def circuit_s0(z, om, dt=DT):
    """S11, S21, S22 (без портов) по амплитудам квантовой схемы. Та же форма выхода, что ph.s0_response."""
    m, rs, rl, q = _matrix(z)
    alpha = 1.0 / (q * ph.FBW)
    u = trotter_step(m, dt)
    rhs = jnp.zeros((N_RES, 2), jnp.complex128).at[0, 0].set(1).at[N_RES - 1, 1].set(1)

    def one(o):
        zz = jnp.exp(-(alpha + 1j * o) * dt)
        k = dt * jnp.linalg.solve(jnp.eye(N_RES) - zz * u, rhs) - dt / 2 * rhs
        r = jnp.array([rs, rl])
        return k[jnp.array([0, N_RES - 1])] * r[:, None] * r[None, :]   # Y (2×2)
    y = jax.vmap(one)(om)
    det = (1 + y[:, 0, 0]) * (1 + y[:, 1, 1]) - y[:, 0, 1] * y[:, 1, 0]
    return jnp.stack([1 - 2 * (1 + y[:, 1, 1]) / det, -2 * y[:, 1, 0] / det, 1 - 2 * (1 + y[:, 0, 0]) / det], -1)


def circuit_response(z, om, dt=DT):
    d2 = jnp.exp(-2 * (ph.ref.ETA_A * om + ph.ref.ETA_B) - 2j * (ph.ref.PHASE_A * om + ph.ref.PHASE_B))
    return circuit_s0(z, om, dt) * d2[:, None]


# ---------- проверка: полная схема на 12 кубитах (4096 амплитуд) ----------

def full_circuit_amplitudes(m, n_steps, dt=DT):
    """Явная симуляция 12-кубитной схемы из |1⟩ на кубите 0. -> амплитуды |1⟩ на кубите 11 и утечка из сектора."""
    m = np.asarray(m)
    state = np.zeros((2,) * N_RES, complex); state[(1,) + (0,) * (N_RES - 1)] = 1

    def xy(st, i, j, theta):
        c, s = np.cos(m[i, j] * theta), np.sin(m[i, j] * theta)
        st = np.moveaxis(st, (i, j), (0, 1)).copy()
        a01, a10 = st[0, 1].copy(), st[1, 0].copy()
        st[0, 1], st[1, 0] = c * a01 + 1j * s * a10, 1j * s * a01 + c * a10
        return np.moveaxis(st, (0, 1), (i, j))

    def phase(st, i, phi):
        st = np.moveaxis(st, i, 0).copy(); st[1] *= np.exp(1j * phi)
        return np.moveaxis(st, 0, i)
    target = (0,) * (N_RES - 1) + (1,)
    amps = []
    for _ in range(n_steps):
        for i, j in PAIRS:                                         # u = G1..Gk D Gk..G1 действует справа налево
            state = xy(state, i, j, dt / 2)
        for i in range(N_RES):
            state = phase(state, i, m[i, i] * dt)
        for i, j in reversed(PAIRS):
            state = xy(state, i, j, dt / 2)
        amps.append(state[target])
    ones = np.array([np.sum(np.abs(np.moveaxis(state, i, 0)[1]) ** 2) for i in range(N_RES)]).sum()
    return np.array(amps), float(abs(ones - 1))                    # ones = среднее число возбуждений
