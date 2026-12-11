"""Выбор исправления гомотопии — только на разработке (synth_dev, em_dev); финальные сплиты не трогает.

Варианты от одного старта: LM (200 итераций, как M2/M0), A — текущая гомотопия (β 1, .3, .1, 0),
Bfix — без β=1 (β .3, .1, 0) и с трапециевидными весами на концах ядра, safeA/safeBfix — выбор между
гомотопией и LM по невязке на измеренных данных (истина не нужна).
Запуск: python dev_homotopy_variants.py <synth_dev|em_dev> <cnn|zero> <N> <tag>; веса — через CASE02_WEIGHTS.
"""
import json
import sys
import time
import numpy as np
import run_methods as rm          # включает float64
import physics as ph
import data as dt
import homotopy as hm

SPLIT, START, N, TAG = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
assert SPLIT in ('synth_dev', 'em_dev'), 'только разработка'
_KERNEL = hm.poisson_kernel


def kernel_fixed(om, beta):
    """Как hm.poisson_kernel, но концевые узлы с весом h/2 (трапеции)."""
    k = _KERNEL(om, beta)
    if beta:
        k = k.copy()
        k[:, [0, -1]] /= 2
    return k


def homotopy(z0, s3, om, betas, kernel):
    hm.poisson_kernel = kernel
    try:
        out = [hm.lm_homotopy(z0[i:i + rm.CHUNK], s3[i:i + rm.CHUNK], om, betas) for i in range(0, len(z0), rm.CHUNK)]
    finally:
        hm.poisson_kernel = _KERNEL
    return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])


def stats(name, z, sse, sse_lm, secs):
    s = {'variant': name, 'sec_per_ex': secs / len(z), 'sse_median': float(np.median(sse)),
         'worse_than_LM_2x': float(np.mean(sse > 2 * sse_lm)), 'better_than_LM_2x': float(np.mean(sse < sse_lm / 2)),
         'on_bound': float(np.mean(np.abs(z) >= ph.Z_MAX - 1e-3))}
    if SPLIT.startswith('synth'):
        s['converged'] = float(np.mean(sse < rm.CONV_SSE))
    return s


d = dt.load(SPLIT)
S, f = d['S'][:N], d['f']
om, s3 = ph.omega(f), dt.s3(S)
z0 = rm.cnn_predict(0, dt.cnn_inputs(S, f)) if START == 'cnn' else np.zeros((N, 30))
runs = {}
t = time.time(); runs['LM'] = (*rm.lm(z0, s3, om), time.time() - t)
t = time.time(); runs['A'] = (*homotopy(z0, s3, om, hm.BETAS, _KERNEL), time.time() - t)
t = time.time(); runs['Bfix'] = (*homotopy(z0, s3, om, (0.3, 0.1, 0.0), kernel_fixed), time.time() - t)
sse_lm = runs['LM'][1]
for h in ('A', 'Bfix'):                  # safe: из гомотопии и LM — решение с меньшей невязкой по данным
    zh, sh, th = runs[h]
    pick = sh < sse_lm
    runs['safe' + h] = (np.where(pick[:, None], zh, runs['LM'][0]), np.minimum(sh, sse_lm), th + runs['LM'][2])
res = [stats(k, z, s, sse_lm, secs) for k, (z, s, secs) in runs.items()]
meta = {'split': SPLIT, 'start': START, 'N': N, 'weights': rm.WEIGHTS}
json.dump({'meta': meta, 'variants': res}, open(f'{rm.RES}/dev_hfix_{TAG}.json', 'w'), ensure_ascii=False, indent=1)
np.savez(f'{rm.RES}/dev_hfix_{TAG}.npz', **{f'z_{k}': v[0] for k, v in runs.items()}, **{f'sse_{k}': v[1] for k, v in runs.items()})
print(json.dumps(meta, ensure_ascii=False))
for r in res:
    print('  '.join(f'{k}={v:.4g}' if isinstance(v, float) else f'{k}={v}' for k, v in r.items()), flush=True)
