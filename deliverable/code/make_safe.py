"""Исправленная гомотопия (M4s, Qhs, Qchs, M0hs; в отчёте — M4′ и т.д.): из гомотопии и обычного LM от одного старта
берётся решение с меньшей невязкой по измеренным данным (истина не нужна). Вариант выбран только на разработке
(dev_homotopy_variants.py, results/dev_hfix_*.json) и добавлен после финала. Обе половины уже посчитаны.
python make_safe.py [SPLIT ...] — по умолчанию все сплиты, где есть обе половины пары."""
import os
import sys
import numpy as np
import pandas as pd
import evaluate as ev
from run_methods import RES, CONV_SSE

PAIRS = {'M4s': ('M2', 'M4'), 'Qhs': ('Q', 'Qh'), 'Qchs': ('Qc', 'Qch'), 'M0hs': ('M0', 'M0h')}
SPLITS = sys.argv[1:] or ['synth_dev', 'synth_test', 'em_dev', 'em_hold', 'em_final5k']


def load(m, split):
    return np.load(f'{RES}/z_{m}_{split}.npy'), pd.read_csv(f'{RES}/per_example_{m}_{split}.csv')


def safe(name, lm, hom, split):
    (z_lm, p_lm), (z_h, p_h) = load(lm, split), load(hom, split)
    assert (p_lm['sample_id'] == p_h['sample_id']).all(), 'порядок примеров различается'
    s_lm, s_h = p_lm['residual_sse'].to_numpy(), p_h['residual_sse'].to_numpy()
    pick = s_h < s_lm
    z = np.where(pick[:, None], z_h, z_lm)
    sse = np.where(pick, s_h, s_lm)
    assert (sse <= s_lm).all() and (sse <= s_h).all()
    extra = {'time_s': p_lm['time_s'].to_numpy() + p_h['time_s'].to_numpy(), 'residual_sse': sse}   # считаются обе половины
    if split.startswith('synth'):
        extra['converged'] = sse < CONV_SSE
    rows, summ = ev.evaluate(name, split, z, extra)
    rows['picked'] = np.where(pick, hom, lm)
    summ.update({'variant_of': f'min residual_sse({lm}, {hom})', 'homotopy_picked_share': float(pick.mean()),
                 'note': 'добавлено после финала; вариант выбран только на разработке'})
    ev.save(rows, summ, RES)
    np.save(f'{RES}/z_{name}_{split}.npy', z)
    ev.plot_best_worst(name, split, z, os.path.join(RES, 'plots'))
    print(name, split, f"R2 {summ['R2']:.5f} mae {summ['mae_mag']:.5f} гомотопия выбрана {pick.mean():.1%}", flush=True)


for split in SPLITS:
    for name, (lm, hom) in PAIRS.items():
        if all(os.path.exists(f'{RES}/{k}_{m}_{split}.{e}') for m in (lm, hom) for k, e in (('z', 'npy'), ('per_example', 'csv'))):
            safe(name, lm, hom, split)
