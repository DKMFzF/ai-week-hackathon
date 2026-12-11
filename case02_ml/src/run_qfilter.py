"""Эксперимент «фильтр как квантовая система»: python run_qfilter.py [N=200]

1) схема на 12 кубитах (4096 амплитуд) = 12-мерное подпространство одного возбуждения;
2) отклик схемы = эталон организаторов, ошибка Троттера по шагу Δt;
3) обучение гамильтониана: M подбирается так, чтобы схема воспроизвела измеренные S (LM из старта CNN),
   сравнение с классическим M2 на тех же фильтрах;
4) оценка числа измерений и глубины схемы для реального квантового процессора.
-> results/qfilter_summary.json, results/qfilter_learning.csv
"""
import sys, os, time, json
import jax; jax.config.update('jax_enable_x64', True)
import jax.numpy as jnp
import numpy as np, pandas as pd
import physics as ph, data as dt, quantum_filter as qf, ref
from run_methods import RES, cnn_predict, CONV_SSE, N_ITER, CHUNK

DTS = (0.05, 0.02, 0.01)
QF_CHUNK = 10                                                     # якобиан через 256 решений 12×12 на пример: память ~ CHUNK


def lm_circuit(z0, s3, om, dt_, n_iter=N_ITER):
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
    out = [fn(jnp.asarray(z0[i:i + QF_CHUNK]), jnp.asarray(s3[i:i + QF_CHUNK])) for i in range(0, len(z0), QF_CHUNK)]
    return np.concatenate([np.asarray(o[0]) for o in out]), np.concatenate([np.asarray(o[1]) for o in out])


def errors(z, zt):
    e = np.abs(z - zt) * np.r_[ph.HALF, 1]                       # в единицах матрицы (Q — в норм. ед.)
    return {g: float(np.median(e[:, s])) for g, s in ph.GROUPS.items() if g != 'Q'}


def main(n):
    d = dt.load('synth_dev')
    S, f, lab = d['S'][:n], d['f'], d['labels'][:n]
    om, s3 = ph.omega(f), dt.s3(S)
    zt = ph.params_to_z(lab[:, :29], lab[:, 29])
    summ = {'n_filters': n}

    # 1) полная схема = подпространство
    diffs, leaks = [], []
    for k in range(5):
        m = np.asarray(qf._matrix(jnp.asarray(zt[k]))[0])
        amps, leak = qf.full_circuit_amplitudes(m, 40)
        u = np.asarray(qf.trotter_step(jnp.asarray(m)))
        sub = [np.linalg.matrix_power(u, i + 1)[11, 0] for i in range(40)]
        diffs.append(np.abs(amps - np.array(sub)).max()); leaks.append(leak)
    summ['check_full_vs_subspace_max_diff'] = float(max(diffs))
    summ['check_excitation_leak_max'] = float(max(leaks))

    # 2) схема = эталонный фильтр
    summ['check_circuit_vs_reference'] = {}
    for dt_ in DTS:
        e = max(np.abs(np.asarray(qf.circuit_response(jnp.asarray(zt[k]), om, dt_))
                       - ref.forward_s(f, ph.to_matrix(lab[k, :29]), lab[k, 29])[:, [0, 1, 1], [0, 0, 1]]).max() for k in range(10))
        summ['check_circuit_vs_reference'][str(dt_)] = float(e)
    print(json.dumps(summ, indent=1), flush=True)

    # 3) обучение гамильтониана из старта CNN; классический M2 на тех же фильтрах — для сравнения
    z0 = cnn_predict(0, dt.cnn_inputs(S, f))
    rows = []
    t = time.time(); zc, sc = ph.lm_batch(z0, s3, om, N_ITER); tc = time.time() - t
    rows.append({'model': 'классический LM (M2)', 'dt': None, 'converged': float(np.mean(sc < CONV_SSE)),
                 'time_per_filter_s': tc / n, **errors(zc, zt)})
    for dt_ in DTS:
        lm_circuit(z0[:QF_CHUNK], s3[:QF_CHUNK], om, dt_, 2)            # компиляция вне замера
        t = time.time(); zq, sq = lm_circuit(z0, s3, om, dt_); tq = time.time() - t
        rows.append({'model': 'квантовая схема', 'dt': dt_, 'converged': float(np.mean(sq < CONV_SSE)),
                     'time_per_filter_s': tq / n, **errors(zq, zt)})
        print(rows[-1], flush=True)
    pd.DataFrame(rows).to_csv(f'{RES}/qfilter_learning.csv', index=False, encoding='utf-8-sig')

    # 4) реальный процессор: точность амплитуд и глубина схемы
    noise = float(np.sqrt(np.median(sc[sc < CONV_SSE]) / (2 * s3[0].size)))   # шум данных на точку (СКО)
    alpha = 1 / (6500 * ph.FBW)
    t_max = 10 / alpha                                             # затухание e^-10
    dt_hw = 0.02
    steps = int(t_max / dt_hw)
    # σ_Y = ε·R²·√(Δt/(2α)) (сумма N независимых ошибок амплитуд с весом e^{-αt}); требуем σ_Y ≈ шум данных
    eps = noise / (ph.CENTER[27] ** 2 * np.sqrt(dt_hw / (2 * alpha)))
    shots_per_amp = 2 / eps ** 2                                  # тест Адамара: Re и Im, по 1/ε² измерений
    summ['hardware_estimate'] = {
        'data_noise_per_point': noise, 'required_amplitude_precision': float(eps),
        'time_steps': steps, 'gates_per_step': 2 * len(qf.PAIRS) + qf.N_RES,
        'max_circuit_depth_gates': steps * (2 * len(qf.PAIRS) + qf.N_RES),
        'shots_per_amplitude': float(shots_per_amp), 'amplitudes_per_response': 3 * steps,
        'shots_per_response': float(3 * steps * shots_per_amp),
        'shots_per_lm_iteration': float(31 * 3 * steps * shots_per_amp)}
    json.dump(summ, open(f'{RES}/qfilter_summary.json', 'w'), indent=1, ensure_ascii=False)
    print(json.dumps(summ['hardware_estimate'], indent=1))


if __name__ == '__main__':
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 200)
