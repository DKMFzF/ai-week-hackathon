"""Метрики кейса (через ref), таблицы для аналитиков, bootstrap-интервалы, графики."""
import os, json
import numpy as np
import pandas as pd
import ref
import physics as ph
import data as dt

N_BOOT, BOOT_SEED = 1000, 0
NAMES = [f'M{i+1}_{j+1}' for i, j in ref.POSITIONS] + ['Q']


def reconstruct(z, f):
    """S по найденным параметрам через эталонный forward; None при сбое."""
    try:
        if not np.isfinite(z).all():
            return None, 'NaN/Inf в параметрах'
        S = ph.full_s(z, f)
        return (S, '') if np.isfinite(S).all() else (None, 'NaN/Inf в S')
    except (ValueError, np.linalg.LinAlgError) as e:
        return None, f'ошибка расчёта: {e}'


def _r2(t, p):
    return 1 - np.sum(np.abs(p - t) ** 2) / np.sum(np.abs(t - t.mean(0)) ** 2)


def evaluate(method, split, z, extra=None):
    """z (N,30) — найденные параметры. extra: dict колонок на пример (time_s, residual, ...).
    Возвращает (per_example DataFrame, summary dict)."""
    d = dt.load(split); f, S, lab = d['f'], d['S'], d['labels']
    rec, why = zip(*[reconstruct(zz, f) for zz in z])
    ok = np.array([r is not None for r in rec])
    x, q = ph.z_to_params(z)
    rows = pd.DataFrame({'sample_id': d['ids'], 'method': method, 'split': split, 'success': ok, 'fail_reason': why})
    for k, n in enumerate(NAMES):
        rows[n] = x[:, k] if k < 29 else q
    for k, v in (extra or {}).items():
        rows[k] = v
    St, Sp = dt.s3(S[ok]), dt.s3(np.stack([r for r in rec if r is not None]))
    rows.loc[ok, 'sse_S'] = np.sum(np.abs(Sp - St) ** 2, axis=(1, 2))
    rows.loc[ok, 'mae_mag'] = np.mean(np.abs(np.abs(Sp) - np.abs(St)), axis=(1, 2))
    summ = {'method': method, 'split': split, 'n_ok': int(ok.sum()), 'n_total': len(ok)}
    resp = ref.response_metrics(S[ok], np.stack([r for r in rec if r is not None]))
    summ.update({'R2': resp['r2'], 'mae_mag': resp['magnitude_mae']})
    boot = np.random.default_rng(BOOT_SEED).integers(0, len(St), (N_BOOT, len(St)))
    r2b = np.array([_r2(St[b], Sp[b]) for b in boot])
    summ['R2_ci_low'], summ['R2_ci_high'] = np.percentile(r2b, [2.5, 97.5])
    if lab is not None:
        mt = [ph.to_matrix(v[:29]) for v in lab[ok]]
        per = [ref.matrix_group_errors(a, ph.to_matrix(b)) for a, b in zip(mt, x[ok])]
        for g in ('diagonal', 'near', 'cross', 'ports'):
            rows.loc[ok, f'err_{g}'] = [p[g] for p in per]
        rows.loc[ok, 'err_Q_pct'] = 100 * np.abs(q[ok] - lab[ok, 29]) / lab[ok, 29]
        pm = ref.parameter_metrics(mt, [ph.to_matrix(b) for b in x[ok]], lab[ok, 29], q[ok])
        summ.update({f'mae_{g}': pm[g] for g in ('diagonal', 'near', 'cross', 'ports')})
        summ['Q_mape_pct'] = pm['q_mape_percent']
        for g in ('diagonal', 'near', 'cross', 'ports', 'Q_pct'):
            col = rows.loc[ok, f'err_{g}'].to_numpy(float)
            b = np.array([col[i].mean() for i in boot])
            key = f'mae_{g}' if g != 'Q_pct' else 'Q_mape_pct'
            summ[f'{key}_ci_low'], summ[f'{key}_ci_high'] = np.percentile(b, [2.5, 97.5])
            summ[f'median_{key}'] = float(np.median(col))                   # среднее искажают расходящиеся примеры
    for k in ('time_s', 'converged'):
        if extra and k in extra:
            summ[{'time_s': 'time_per_example_s', 'converged': 'converged_share'}[k]] = float(np.mean(extra[k]))
    return rows, summ


def save(rows, summ, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    tag = f"{summ['method']}_{summ['split']}"
    rows.to_csv(f'{out_dir}/per_example_{tag}.csv', index=False)
    json.dump(summ, open(f'{out_dir}/summary_{tag}.json', 'w'), indent=1, ensure_ascii=False, default=float)


def plot_best_worst(method, split, z, out_dir):
    """Графики исходных и восстановленных |S| (дБ) для примеров с наименьшей и наибольшей ошибкой."""
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    d = dt.load(split); f = d['f']
    sse = np.array([np.sum(np.abs(dt.s3(ph.full_s(zz, f)[None]) - dt.s3(s[None])) ** 2) if np.isfinite(zz).all() else np.inf
                    for zz, s in zip(z, d['S'])])
    os.makedirs(out_dir, exist_ok=True)
    for kind, k in (('best', int(np.argmin(sse))), ('worst', int(np.argmax(np.where(np.isfinite(sse), sse, -1))))):
        rec = ph.full_s(z[k], f)
        fig, ax = plt.subplots(1, 2, figsize=(11, 4))
        for (i, j), name, c in (((0, 0), 'S11', 'C0'), ((1, 0), 'S21', 'C1'), ((1, 1), 'S22', 'C2')):
            ax[0].plot(f / 1e9, 20 * np.log10(np.abs(d['S'][k, :, i, j]) + 1e-12), c, label=f'{name} исходный')
            ax[0].plot(f / 1e9, 20 * np.log10(np.abs(rec[:, i, j]) + 1e-12), c + '--', label=f'{name} модель')
            ax[1].plot(f / 1e9, np.degrees(np.angle(d['S'][k, :, i, j] * np.conj(rec[:, i, j]))), c, label=name)
        ax[0].set(xlabel='f, ГГц', ylabel='|S|, дБ', ylim=(-120, 5)); ax[0].legend(fontsize=7)
        ax[1].set(xlabel='f, ГГц', ylabel='разность фаз, °'); ax[1].legend(fontsize=7)
        fig.suptitle(f'{method}, {split}: {kind} (SSE={sse[k]:.2e}, {d["ids"][k]})', fontsize=9)
        fig.tight_layout(); fig.savefig(f'{out_dir}/{method}_{split}_{kind}.png', dpi=110); plt.close(fig)
