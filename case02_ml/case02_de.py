"""Кейс 2: извлечение матрицы связи M (29 элементов) и добротности Q_u
методом дифференциальной эволюции (ДЭ) с финальным локальным уточнением.

Файл кладётся рядом с case02_reference.py (импортируется как ref).

Метод
-----
1. S-параметры очищаются от входного/выходного участков: S0 = S / d^2
   (постоянные из раздела 4.2, берутся из ref).
2. Ищется вектор из 30 параметров: 29 элементов M (порядок ref.POSITIONS) и Q_u.
   Целевая функция - нормированная среднеквадратичная ошибка комплексных
   S11, S21, S22 (те же величины, что в R² из раздела 6).
3. Глобальный поиск - ДЭ с самоадаптацией F и CR (jDE) и стратегией DE/rand/1/bin
   (current-to-best/1 доступна через p_best, но сходится преждевременно); популяция считается целиком одним вызовом NumPy.
   Быстрая прямая модель использует разложение блока M[:12,:12] по собственным
   векторам, поэтому для каждой частоты не нужно решать системы 14x14.
4. Лучший вектор уточняется trust-region (scipy.optimize.least_squares).
5. Неоднозначность знаков (J M J, раздел 5.1) снимается "калибровкой":
   M[i,i+1] >= 0 для i=1..11 и M[1,13] >= 0. Метрики из ref этого не требуют,
   но поиск становится в 2^12 раз проще.

Границы поиска считаются по train (команда bounds) и сохраняются в
de_bounds.json. Метки val/test для настройки не используются.

Команды (из каталога с файлами):
    python case02_de.py bounds   --data-root "D:\\загрузки\\данные\\ds_synth_12order"
    python case02_de.py extract  путь\\к\\файлу.s2p
    python case02_de.py evaluate --data-root "D:\\загрузки\\данные\\ds_synth_12order" --split val -n 100
    python case02_de.py evaluate --data-root ... --split test -n 1000
    python case02_de.py evaluate --s2p-dir путь\\к\\электродинамическим\\файлам -n 200 --no-labels
"""
import os
for _v in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')   # матрицы 12x12 - потоки только мешают

import argparse
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares

import case02_reference as ref

HERE = Path(__file__).resolve().parent
BOUNDS_FILE = HERE / 'de_bounds.json'
DEFAULT_DATA_ROOT = r'D:\загрузки\данные\ds_synth_12order'
SPLIT_PREFIX = {'train': 'tr', 'val': 'va', 'test': 'te'}

N_PARAM = 29                      # элементов M; 30-й параметр - Q_u
IDX_DIAG = slice(0, 12)
IDX_NEAR = slice(12, 23)
IDX_CROSS = slice(23, 27)
IDX_PORT = slice(27, 29)
FBW = ref.BW_HZ / ref.F0_HZ


# --------------------------------------------------------------------------
# Представление параметров
# --------------------------------------------------------------------------
def vec_to_matrix(v):
    """(29,) -> (14, 14)."""
    m = np.zeros((14, 14))
    for k, (i, j) in enumerate(ref.POSITIONS):
        m[i, j] = m[j, i] = v[k]
    return m


def matrix_to_vec(m):
    return np.array([m[i, j] for i, j in ref.POSITIONS], dtype=float)


def canonical_gauge(m):
    """Эквивалентная M (J M J) с M[i,i+1] >= 0 и M[0,12] >= 0."""
    m = np.array(m, dtype=float)
    eps = np.ones(14)
    eps[0] = -1.0 if m[0, 12] < 0 else 1.0
    for i in range(11):
        eps[i+1] = eps[i] * (-1.0 if m[i, i+1] < 0 else 1.0)
    return eps[:, None] * m * eps[None, :]


@dataclass
class Bounds:
    lo: np.ndarray        # (29,)
    hi: np.ndarray        # (29,)
    q_lo: float
    q_hi: float

    def to_json(self, path):
        Path(path).write_text(json.dumps(
            {'lo': self.lo.tolist(), 'hi': self.hi.tolist(),
             'q_lo': self.q_lo, 'q_hi': self.q_hi}, indent=1), encoding='utf-8')

    @staticmethod
    def from_json(path):
        d = json.loads(Path(path).read_text(encoding='utf-8'))
        return Bounds(np.array(d['lo']), np.array(d['hi']), d['q_lo'], d['q_hi'])


def default_bounds():
    """Запасные широкие границы, если de_bounds.json ещё не построен."""
    lo, hi = np.zeros(29), np.zeros(29)
    lo[IDX_DIAG], hi[IDX_DIAG] = -1.0, 1.0
    lo[IDX_NEAR], hi[IDX_NEAR] = 0.0, 1.6
    lo[IDX_CROSS], hi[IDX_CROSS] = -0.3, 0.3
    lo[27], hi[27] = 0.0, 2.0
    lo[28], hi[28] = -2.0, 2.0
    return Bounds(lo, hi, 1000., 20000.)


def load_bounds():
    if BOUNDS_FILE.exists():
        return Bounds.from_json(BOUNDS_FILE)
    print('ПРЕДУПРЕЖДЕНИЕ: de_bounds.json не найден, используются широкие '
          'границы по умолчанию. Запустите: python case02_de.py bounds')
    return default_bounds()


# --------------------------------------------------------------------------
# Быстрая прямая модель для пачки кандидатов
# --------------------------------------------------------------------------
class FastModel:
    """S11, S21, S22 без входных/выходных участков для пачки (P, 29)+(P,).

    Блок резонаторов A_rr = g*I + j*(Omega*I - M12), g = 1/(Q*FBW). По
    разложению M12 = V diag(lam) V^T нужны лишь элементы (1,1), (1,12), (12,12)
    обратной матрицы: C_ab = sum_k V_ak V_bk / (g + j*(Omega - lam_k)).
    Порты исключаются через матрицу 2x2: B_pp = (I + K)^-1,
    K = [[m1^2 C11, m1 m2 C1_12], [m1 m2 C1_12, m2^2 C12_12]].
    Совпадает с ref.forward_s (до множителя d^2) - см. тест.
    """

    def __init__(self, f_hz):
        f = np.asarray(f_hz, dtype=float)
        self.omega = (f/ref.F0_HZ - ref.F0_HZ/f)/FBW

    def __call__(self, v, q, chunk=256):
        v = np.atleast_2d(v)
        q = np.atleast_1d(q)
        out = [self._chunk(v[i:i+chunk], q[i:i+chunk]) for i in range(0, len(v), chunk)]
        return np.concatenate(out, axis=0)           # (P, F, 3): S11, S21, S22

    def _chunk(self, v, q):
        P = len(v)
        m12 = np.zeros((P, 12, 12))
        d = np.arange(12)
        m12[:, d, d] = v[:, IDX_DIAG]
        a = np.arange(11)
        m12[:, a, a+1] = v[:, IDX_NEAR]
        m12[:, a+1, a] = v[:, IDX_NEAR]
        for k, (i, j) in enumerate(ref.GROUPS['cross']):
            m12[:, i, j] = m12[:, j, i] = v[:, 23+k]
        lam, vec = np.linalg.eigh(m12)                      # (P,12), (P,12,12)
        v0, v11 = vec[:, 0, :], vec[:, 11, :]               # (P,12)
        g = 1.0/(q*FBW)
        den = g[:, None, None] + 1j*(self.omega[None, :, None] - lam[:, None, :])
        inv = 1.0/den                                       # (P,F,12)
        c11 = np.einsum('pfk,pk->pf', inv, v0*v0)
        c1n = np.einsum('pfk,pk->pf', inv, v0*v11)
        cnn = np.einsum('pfk,pk->pf', inv, v11*v11)
        m1, m2 = v[:, 27:28], v[:, 28:29]
        k11 = m1*m1*c11
        k22 = m2*m2*cnn
        k12 = m1*m2*c1n
        det = (1+k11)*(1+k22) - k12*k12
        s11 = 1 - 2*(1+k22)/det
        s22 = 1 - 2*(1+k11)/det
        s21 = -2*k12/det
        return np.stack([s11, s21, s22], axis=-1)


def deembed(f_hz, s):
    """S0 = D^-1 S D^-1 (одинаковые участки): (F,2,2) -> (F,3) [S11,S21,S22]."""
    omega = (f_hz/ref.F0_HZ - ref.F0_HZ/f_hz)/FBW
    phi = ref.PHASE_A*omega + ref.PHASE_B
    eta = ref.ETA_A*omega + ref.ETA_B
    d2 = np.exp(-2*eta - 2j*phi)
    s21 = 0.5*(s[:, 1, 0] + s[:, 0, 1])
    return np.stack([s[:, 0, 0], s21, s[:, 1, 1]], axis=-1)/d2[:, None]


# --------------------------------------------------------------------------
# Дифференциальная эволюция
# --------------------------------------------------------------------------
@dataclass
class DEConfig:
    pop_per_dim: int = 20         # размер популяции = pop_per_dim * 30
    max_gen: int = 1500
    f_search_points: int = 128    # число частот на этапе ДЭ (прореживание)
    tol: float = 1e-9             # остановка по нормированной ошибке
    patience: int = 250           # поколений без заметного улучшения
    min_improve: float = 1e-3     # "заметное" = относительное улучшение лучшей
    n_restarts: int = 2           # перезапусков при плохой сходимости
    good_loss: float = 1e-4       # ниже этого перезапуск не нужен
    p_best: float = 0.0           # доля мутаций current-to-best/1 (0 = только rand/1:
                                  # надёжнее против локальных минимумов)
    polish: bool = True
    polish_nfev: int = 60
    log_weight: float = 0.0       # вес слагаемого по логарифму модуля (0 - выкл.)
    seed: int = 0


class Problem:
    """Целевая функция для одного примера в нормированном кубе [0,1]^30."""

    def __init__(self, f_hz, s0, bounds, log_weight=0.0):
        self.model = FastModel(f_hz)
        self.s0 = s0
        self.energy = float(np.mean(np.abs(s0)**2))
        self.lo, self.hi = bounds.lo, bounds.hi
        self.lq_lo, self.lq_hi = np.log(bounds.q_lo), np.log(bounds.q_hi)
        self.log_weight = log_weight
        self.log_s0 = 20*np.log10(np.maximum(np.abs(s0), 1e-4))
        self.nfev = 0

    def decode(self, x):
        x = np.atleast_2d(x)
        v = self.lo + x[:, :N_PARAM]*(self.hi - self.lo)
        q = np.exp(self.lq_lo + x[:, N_PARAM]*(self.lq_hi - self.lq_lo))
        return v, q

    def encode(self, v, q):
        x = np.empty(N_PARAM+1)
        x[:N_PARAM] = (v - self.lo)/(self.hi - self.lo)
        x[N_PARAM] = (np.log(q) - self.lq_lo)/(self.lq_hi - self.lq_lo)
        return x

    def loss_phys(self, v, q):
        pred = self.model(v, q)
        self.nfev += len(pred)
        err = np.mean(np.abs(pred - self.s0[None])**2, axis=(1, 2))/self.energy
        if self.log_weight:
            lp = 20*np.log10(np.maximum(np.abs(pred), 1e-4))
            err = err + self.log_weight*1e-4*np.mean((lp - self.log_s0[None])**2, axis=(1, 2))
        return np.where(np.isfinite(err), err, np.inf)

    def loss(self, x):
        v, q = self.decode(x)
        return self.loss_phys(v, q)


def run_de(prob, cfg, rng, seeds=()):
    """Один запуск jDE. Возвращает (x_best, loss_best, число поколений)."""
    D = N_PARAM + 1
    NP = cfg.pop_per_dim*D
    X = rng.random((NP, D))
    for k, xs in enumerate(seeds):         # необязательные "затравки"
        X[k] = xs
    fit = prob.loss(X)
    F = rng.uniform(0.3, 0.9, NP)
    CR = rng.uniform(0.1, 0.9, NP)
    best_hist, stall = fit.min(), 0
    gens = 0
    for gens in range(1, cfg.max_gen+1):
        ib = int(np.argmin(fit))
        # jDE: изредка пересэмплируем F и CR особи
        Fn = np.where(rng.random(NP) < 0.1, rng.uniform(0.1, 1.0, NP), F)
        CRn = np.where(rng.random(NP) < 0.1, rng.random(NP), CR)
        # три различных случайных индекса, отличных от i
        idx = np.arange(NP)
        r1 = (idx + rng.integers(1, NP, NP)) % NP
        r2 = (idx + rng.integers(1, NP, NP)) % NP
        r3 = (idx + rng.integers(1, NP, NP)) % NP
        bad = (r1 == r2) | (r1 == r3) | (r2 == r3)
        while bad.any():
            r2[bad] = (idx[bad] + rng.integers(1, NP, bad.sum())) % NP
            r3[bad] = (idx[bad] + rng.integers(1, NP, bad.sum())) % NP
            bad = (r1 == r2) | (r1 == r3) | (r2 == r3)
        Fc = Fn[:, None]
        v_rand = X[r1] + Fc*(X[r2] - X[r3])
        v_best = X + Fc*(X[ib][None] - X) + Fc*(X[r1] - X[r2])
        use_best = rng.random(NP) < cfg.p_best
        V = np.where(use_best[:, None], v_best, v_rand)
        # биномиальное скрещивание
        cross = rng.random((NP, D)) < CRn[:, None]
        cross[idx, rng.integers(0, D, NP)] = True
        U = np.where(cross, V, X)
        # границы: отражение к середине между родителем и границей
        U = np.where(U < 0, X/2, U)
        U = np.where(U > 1, (X+1)/2, U)
        fu = prob.loss(U)
        win = fu <= fit
        X[win], fit[win] = U[win], fu[win]
        F[win], CR[win] = Fn[win], CRn[win]
        cur = fit.min()
        if cur < cfg.tol:
            break
        if cur < best_hist*(1 - cfg.min_improve):
            best_hist, stall = cur, 0
        else:
            stall += 1
            if stall >= cfg.patience:
                break
    ib = int(np.argmin(fit))
    return X[ib].copy(), float(fit[ib]), gens


def polish(prob, x, cfg):
    """Локальное уточнение в физических переменных (Q - в логарифме)."""
    v0, q0 = prob.decode(x)
    v0, q0 = v0[0], q0[0]
    lo = np.append(prob.lo, prob.lq_lo)
    hi = np.append(prob.hi, prob.lq_hi)
    # при полировке разрешаем немного выйти за границы, кроме знаков калибровки
    span = hi - lo
    lo_p, hi_p = lo - 0.05*span, hi + 0.05*span
    lo_p[IDX_NEAR], lo_p[27] = np.maximum(lo[IDX_NEAR], 0), max(lo[27], 0)
    p0 = np.append(v0, np.log(q0))
    n_sig = prob.s0.size
    scale = np.sqrt(prob.energy*n_sig)

    def resid_batch(P):
        pred = prob.model(P[:, :N_PARAM], np.exp(P[:, N_PARAM]))
        prob.nfev += len(P)
        d = (pred - prob.s0[None]).reshape(len(P), -1)/scale
        return np.concatenate([d.real, d.imag], axis=1)

    def fun(p):
        return resid_batch(p[None])[0]

    def jac(p):
        h = 1e-6*np.maximum(1.0, np.abs(p))
        P = np.repeat(p[None], len(p)+1, axis=0)
        P[1:][np.arange(len(p)), np.arange(len(p))] += h
        R = resid_batch(P)
        return ((R[1:] - R[0])/h[:, None]).T

    res = least_squares(fun, np.clip(p0, lo_p, hi_p), jac=jac, bounds=(lo_p, hi_p),
                        method='trf', x_scale='jac', max_nfev=cfg.polish_nfev,
                        xtol=1e-12, ftol=1e-12, gtol=1e-12)
    v, q = res.x[:N_PARAM], float(np.exp(res.x[N_PARAM]))
    return v, q, float(prob.loss_phys(v[None], np.array([q]))[0])


def extract(f_hz, s, bounds=None, cfg=None):
    """Извлечение M и Q_u для одного примера.

    f_hz: (F,) частоты в Гц; s: (F,2,2) комплексные S-параметры.
    Возвращает dict: m (14x14), q, vec (29,), s_pred (F,2,2) на исходной
    сетке (через ref.forward_s), loss, nfev, gens, time_s.
    """
    cfg = cfg or DEConfig()
    bounds = bounds or load_bounds()
    t0 = time.perf_counter()
    f_hz = np.asarray(f_hz, dtype=float)
    s = np.asarray(s, dtype=complex)
    s0 = deembed(f_hz, s)
    step = max(1, int(np.ceil(len(f_hz)/cfg.f_search_points)))
    prob = Problem(f_hz[::step], s0[::step], bounds, cfg.log_weight)
    rng = np.random.default_rng(cfg.seed)

    best_x, best_loss, total_gens = None, np.inf, 0
    for _ in range(cfg.n_restarts + 1):
        x, l, g = run_de(prob, cfg, rng)
        total_gens += g
        if l < best_loss:
            best_x, best_loss = x, l
        if best_loss < cfg.good_loss:
            break
    v, q = prob.decode(best_x)
    v, q = v[0], float(q[0])
    if cfg.polish:
        full = Problem(f_hz, s0, bounds, cfg.log_weight)   # полировка по всей сетке
        v, q, _ = polish(full, full.encode(v, q), cfg)
        prob.nfev += full.nfev
    m = vec_to_matrix(v)
    s_pred = ref.forward_s(f_hz, m, q)
    full_loss = float(np.mean(np.abs(deembed(f_hz, s_pred) - s0)**2)/np.mean(np.abs(s0)**2))
    return {'m': m, 'q': q, 'vec': v, 's_pred': s_pred, 'loss': full_loss,
            'nfev': prob.nfev, 'gens': total_gens, 'time_s': time.perf_counter()-t0}


# --------------------------------------------------------------------------
# Данные, границы, оценка
# --------------------------------------------------------------------------
def list_split(data_root, split):
    d = Path(data_root)/split
    files = sorted(p for p in os.listdir(d) if p.lower().endswith('.s2p'))
    if not files:
        raise FileNotFoundError(f'В {d} нет .s2p файлов')
    return [d/p for p in files]


def pick(files, n, seed):
    if n is None or n >= len(files):
        return files
    rng = np.random.default_rng(seed)
    return [files[i] for i in sorted(rng.choice(len(files), n, replace=False))]


def build_bounds(data_root, n=5000, seed=0, margin=0.1):
    """Границы по меткам ТОЛЬКО из train (в калиброванной по знакам форме)."""
    files = pick(list_split(data_root, 'train'), n, seed)
    V, Q = [], []
    for p in files:
        m, q = ref.read_labels(p)
        V.append(matrix_to_vec(canonical_gauge(m)))
        Q.append(q)
    V, Q = np.array(V), np.array(Q)
    lo, hi = V.min(0), V.max(0)
    span = np.maximum(hi - lo, 1e-3)
    lo, hi = lo - margin*span, hi + margin*span
    lo[IDX_NEAR] = np.maximum(lo[IDX_NEAR], 0.0)      # калибровка знаков
    lo[27] = max(lo[27], 0.0)
    qs = np.log(Q)
    qspan = qs.max() - qs.min()
    b = Bounds(lo, hi, float(np.exp(qs.min() - margin*qspan)), float(np.exp(qs.max() + margin*qspan)))
    b.to_json(BOUNDS_FILE)
    return b, len(files)


def _work(args):
    path, labels, cfg_dict = args
    cfg = DEConfig(**cfg_dict)
    bounds = load_bounds()
    rec = {'file': Path(path).name, 'ok': False, 'error': ''}
    try:
        f, s = ref.read_s2p(path)
        r = extract(f, s, bounds, cfg)
        ref.validate_parameters(r['m'], r['q'])
        if not np.isfinite(r['s_pred']).all():
            raise ValueError('NaN/Inf в восстановленных S')
        rec.update(ok=True, loss=r['loss'], time_s=r['time_s'], nfev=r['nfev'],
                   gens=r['gens'], q_pred=r['q'], m_pred=r['m'], s_true=s, s_pred=r['s_pred'])
        if labels:
            rec['m_true'], rec['q_true'] = ref.read_labels(path)
    except Exception as exc:                                   # noqa: BLE001
        rec['error'] = f'{type(exc).__name__}: {exc}'
    return rec


def evaluate(files, labels, cfg, workers, out_dir):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(str(p), labels, asdict(cfg)) for p in files]
    t0 = time.perf_counter()
    if workers > 1:
        with ProcessPoolExecutor(workers) as ex:
            recs = list(ex.map(_work, jobs, chunksize=1))
    else:
        recs = [_work(j) for j in jobs]
    wall = time.perf_counter() - t0
    ok = [r for r in recs if r['ok']]
    summary = {'n_total': len(recs), 'n_ok': len(ok), 'n_failed': len(recs)-len(ok),
               'failure_reasons': sorted({r['error'] for r in recs if not r['ok']}),
               'wall_time_s': wall, 'workers': workers, 'config': asdict(cfg)}
    if ok:
        s_true = np.array([r['s_true'] for r in ok])
        s_pred = np.array([r['s_pred'] for r in ok])
        summary['response'] = ref.response_metrics(s_true, s_pred)
        t = np.array([r['time_s'] for r in ok])
        summary['time_per_example_s'] = {'mean': float(t.mean()), 'median': float(np.median(t)),
                                         'max': float(t.max())}
        if labels:
            summary['parameters'] = ref.parameter_metrics(
                np.array([r['m_true'] for r in ok]), np.array([r['m_pred'] for r in ok]),
                [r['q_true'] for r in ok], [r['q_pred'] for r in ok])
        err = np.sum(np.abs(s_pred - s_true)[..., [0, 1, 1], [0, 0, 1]]**2, axis=(1, 2))
        order = np.argsort(err)
        summary['best_example'] = {'file': ok[order[0]]['file'], 'sq_error': float(err[order[0]])}
        summary['worst_example'] = {'file': ok[order[-1]]['file'], 'sq_error': float(err[order[-1]])}
        _plot_pair(ok[order[0]], out_dir/'best_example.png', 'наименьшая ошибка')
        _plot_pair(ok[order[-1]], out_dir/'worst_example.png', 'наибольшая ошибка')
    with open(out_dir/'per_example.csv', 'w', newline='', encoding='utf-8') as fh:
        w = csv.writer(fh)
        w.writerow(['file', 'ok', 'loss', 'time_s', 'gens', 'q_pred', 'q_true', 'error'])
        for r in recs:
            w.writerow([r['file'], r['ok'], r.get('loss', ''), r.get('time_s', ''), r.get('gens', ''),
                        r.get('q_pred', ''), r.get('q_true', ''), r['error']])
    (out_dir/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    return summary


def _plot_pair(rec, path, title):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        return
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    for ax, (name, (a, b)) in zip(axes, {'S11': (0, 0), 'S21': (1, 0), 'S22': (1, 1)}.items()):
        for s, lab, ls in ((rec['s_true'], 'исходные', '-'), (rec['s_pred'], 'модель', '--')):
            ax.plot(20*np.log10(np.maximum(np.abs(s[:, a, b]), 1e-6)), ls, label=lab)
        ax.set_title(name); ax.set_xlabel('номер частотной точки'); ax.set_ylabel('дБ'); ax.grid(alpha=.3)
    axes[0].legend()
    fig.suptitle(f"{rec['file']} - {title}")
    fig.tight_layout(); fig.savefig(path, dpi=130); plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='cmd', required=True)

    def add_de_args(sp):
        sp.add_argument('--pop-per-dim', type=int, default=DEConfig.pop_per_dim)
        sp.add_argument('--max-gen', type=int, default=DEConfig.max_gen)
        sp.add_argument('--restarts', type=int, default=DEConfig.n_restarts)
        sp.add_argument('--search-points', type=int, default=DEConfig.f_search_points)
        sp.add_argument('--no-polish', action='store_true')
        sp.add_argument('--log-weight', type=float, default=DEConfig.log_weight)
        sp.add_argument('--seed', type=int, default=0)

    sb = sub.add_parser('bounds', help='границы поиска по train')
    sb.add_argument('--data-root', default=DEFAULT_DATA_ROOT)
    sb.add_argument('-n', type=int, default=5000)
    sb.add_argument('--seed', type=int, default=0)

    se = sub.add_parser('extract', help='извлечь параметры одного S2P')
    se.add_argument('file', type=Path)
    add_de_args(se)

    sv = sub.add_parser('evaluate', help='оценка на выборке')
    sv.add_argument('--data-root', default=DEFAULT_DATA_ROOT)
    sv.add_argument('--split', default='val', choices=['val', 'test', 'train'])
    sv.add_argument('--s2p-dir', type=Path, help='каталог с файлами (вместо data-root/split)')
    sv.add_argument('--no-labels', action='store_true', help='нет эталонных M и Q (электродинамика)')
    sv.add_argument('-n', type=int, default=100)
    sv.add_argument('--sample-seed', type=int, default=0)
    sv.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 2) - 1))
    sv.add_argument('--out', type=Path, default=HERE/'results')
    add_de_args(sv)

    a = p.parse_args()
    if a.cmd == 'bounds':
        b, n = build_bounds(a.data_root, a.n, a.seed)
        print(f'Границы по {n} примерам train сохранены в {BOUNDS_FILE}')
        print('Q:', round(b.q_lo), '...', round(b.q_hi))
        return
    cfg = DEConfig(pop_per_dim=a.pop_per_dim, max_gen=a.max_gen, n_restarts=a.restarts,
                   f_search_points=a.search_points, polish=not a.no_polish,
                   log_weight=a.log_weight, seed=a.seed)
    if a.cmd == 'extract':
        f, s = ref.read_s2p(a.file)
        r = extract(f, s, load_bounds(), cfg)
        np.set_printoptions(precision=5, suppress=True, linewidth=160)
        print('Q_u =', r['q'])
        print('M (29 независимых элементов, порядок ref.POSITIONS):\n', r['vec'])
        print(f"ошибка (норм. MSE) = {r['loss']:.3e}, поколений = {r['gens']}, время = {r['time_s']:.2f} с")
        return
    if a.s2p_dir:
        files = pick(sorted(a.s2p_dir.glob('*.s2p')), a.n, a.sample_seed)
        labels = not a.no_labels
        out = a.out/a.s2p_dir.name
    else:
        files = pick(list_split(a.data_root, a.split), a.n, a.sample_seed)
        labels = True
        out = a.out/a.split
    summary = evaluate(files, labels, cfg, a.workers, out)
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print('Результаты сохранены в', out)


if __name__ == '__main__':
    main()
