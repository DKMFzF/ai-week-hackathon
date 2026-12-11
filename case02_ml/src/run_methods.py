"""Запуск методов: python run_methods.py METHOD SPLIT [N]

M0 — LM из номинальной матрицы (без ML)
M1 — только CNN (seed 0)
M2 — CNN (seed 0) -> LM
M2a — CNN (seed 0) -> Adam (абляция: прямая оптимизация из статьи вместо LM)
M3 — ансамбль CNN (seeds 0,1,2) -> мультистарт LM (+ среднее) с MAP-априором, выбор по невязке
M4 — CNN (seed 0) -> гомотопия по комплексной частоте (ядро Пуассона, β 1 -> 0.3 -> 0.1 -> 0) + LM
M0h — номинал -> та же гомотопия (без ML): вклад комплексного анализа отдельно от сети
Q / Qc — квантовая / классическая голова того же размера -> LM;  Qh / Qch — те же головы -> гомотопия
Результаты: ../results/per_example_*.csv, summary_*.json, z_*.npy
"""
import sys, os, time, json
import jax; jax.config.update('jax_enable_x64', True)
import numpy as np
import physics as ph, models as md, data as dt, evaluate as ev, homotopy as hm

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get('CASE02_RESULTS', os.path.join(HERE, '..', 'results'))
WEIGHTS = os.environ.get('CASE02_WEIGHTS', os.path.join(HERE, '..', 'weights'))
N_ITER, CHUNK, CONV_SSE = 200, int(os.environ.get('CASE02_CHUNK', 100)), 1e-3   # CHUNK на результат не влияет (vmap по примерам)          # CONV_SSE: порог сходимости на синтетике (пол ~1e-6, сбой ~1)
SEEDS = (0, 1, 2)


def cnn_predict(seed, x):
    model, p = md.CNN(), md.load_params(f'{WEIGHTS}/cnn_seed{seed}.npz')
    fn = jax.jit(lambda a: model.apply(p, a))
    return np.concatenate([np.asarray(fn(x[i:i + 500]), np.float64) for i in range(0, len(x), 500)])


def lm(z0, s3, om, mu=None, pw=None):
    out = [ph.lm_batch(z0[i:i + CHUNK], s3[i:i + CHUNK], om, N_ITER,
                       None if mu is None else mu[i:i + CHUNK], pw) for i in range(0, len(z0), CHUNK)]
    return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])


def hom(z0, s3, om):
    out = [hm.lm_homotopy(z0[i:i + CHUNK], s3[i:i + CHUNK], om) for i in range(0, len(z0), CHUNK)]
    return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])


def warmup(s3, om):
    ph.lm_batch(np.zeros((CHUNK, 30)), s3[:1].repeat(CHUNK, 0), om, N_ITER)   # компиляция не входит во время


def run(method, split, n=None):
    d = dt.load(split)
    S, f = (d['S'], d['f']) if n is None else (d['S'][:n], d['f'])
    om, s3 = ph.omega(f), dt.s3(S)
    N = len(S)
    if method not in ('M1', 'M2a'):
        warmup(s3, om)
    if method in ('M4', 'M0h', 'Qh', 'Qch'):
        hom(np.zeros((CHUNK, 30)), s3[:1].repeat(CHUNK, 0), om)                  # компиляция стадий гомотопии
    t = time.time()
    if method == 'M0':
        z, sse = lm(np.zeros((N, 30)), s3, om)
    elif method == 'M1':
        x = dt.cnn_inputs(S, f)
        cnn_predict(0, x[:2]); t = time.time()
        z = cnn_predict(0, x); sse = None
    elif method == 'M2':
        z, sse = lm(cnn_predict(0, dt.cnn_inputs(S, f)), s3, om)
    elif method == 'M4':
        z, sse = hom(cnn_predict(0, dt.cnn_inputs(S, f)), s3, om)
    elif method == 'M0h':
        z, sse = hom(np.zeros((N, 30)), s3, om)
    elif method == 'M2a':
        z0 = cnn_predict(0, dt.cnn_inputs(S, f))
        out = [ph.adam_batch(z0[i:i + CHUNK], s3[i:i + CHUNK], om) for i in range(0, N, CHUNK)]
        z, sse = np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])
    elif method == 'M3':
        preds = np.stack([cnn_predict(s, dt.cnn_inputs(S, f)) for s in SEEDS])
        mean = preds.mean(0)
        sigma_z = json.load(open(f'{WEIGHTS}/sigma_z.json'))['sigma_z']           # ошибка CNN по параметру (synth_dev)
        sigma_s = json.load(open(f'{WEIGHTS}/sigma_s.json'))['em' if split.startswith('em') else 'synth']
        pw = np.sqrt(sigma_s) / np.asarray(sigma_z)                               # MAP: вес априора = шум данных / ошибка сети
        cand = [lm(z0, s3, om, mu=mean, pw=pw) for z0 in list(preds) + [mean]]   # 4 старта, выбор по невязке данных
        zs, ss = np.stack([c[0] for c in cand]), np.stack([c[1] for c in cand])
        best = np.argmin(ss, 0)
        z, sse = zs[best, np.arange(N)], ss[best, np.arange(N)]
    elif method in ('Q', 'Qc', 'Qh', 'Qch'):
        import quantum as qn, run_q
        kind = 'quantum' if method in ('Q', 'Qh') else 'classic'
        h = np.load(f'{WEIGHTS}/q_heads.npz')
        p = {k.split('/', 1)[1]: jax.numpy.asarray(v) for k, v in h.items() if k.startswith(kind + '/')}
        zc, _ = run_q.embed(dt.cnn_inputs(S, f), md.load_params(f'{WEIGHTS}/cnn_seed0.npz'))
        z0 = np.asarray(qn.predict(kind, p, jax.numpy.asarray(zc, jax.numpy.float32)), np.float64)
        z, sse = (hom if method.endswith('h') else lm)(z0, s3, om)       # Qh/Qch — доводка гомотопией
    else:
        raise ValueError(method)
    elapsed = time.time() - t
    extra = {'time_s': np.full(N, elapsed / N)}
    if sse is not None:
        extra['residual_sse'] = sse
        if split.startswith('synth'):
            extra['converged'] = sse < CONV_SSE
    tag = f'{method}_{split}' + ('' if n is None else f'_n{n}')
    os.makedirs(RES, exist_ok=True)
    np.save(f'{RES}/z_{tag}.npy', z)
    if n is None:
        rows, summ = ev.evaluate(method, split, z, extra)
        summ.update({'batch_size': CHUNK, 'lm_iterations': N_ITER, 'hardware': os.environ.get('CASE02_HW', 'CPU 8 cores (local), JAX float64')})
        ev.save(rows, summ, RES)
        ev.plot_best_worst(method, split, z, os.path.join(RES, 'plots'))
        print(json.dumps(summ, ensure_ascii=False, default=float, indent=1))
    else:
        print(tag, f'{elapsed / N * 1e3:.0f} ms/ex', 'converged', None if sse is None else float(np.mean(sse < CONV_SSE)))
    return z


if __name__ == '__main__':
    run(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else None)
