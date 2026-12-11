"""Склейка финала на ЭД: em_rest4k (4000) + em_hold (1000) = em_final5k (все 5000 вне разработки).
python merge_em5k.py METHOD   — считает метрики и ДИ по 5000, части убирает в results/parts/."""
import sys, os, json, shutil
import numpy as np, pandas as pd
import evaluate as ev
from run_methods import RES

m = sys.argv[1]
R4 = ('em_r1', 'em_r2', 'em_r3', 'em_r4')               # em_rest4k, посчитанный четвертями
rest = R4 if all(os.path.exists(f'{RES}/z_{m}_{p}.npy') for p in R4) else ('em_rest4k',)
parts = rest + ('em_hold',)                           # порядок = порядок индексов em_final5k (perm[1000:5000], perm[5000:])
z = np.concatenate([np.load(f'{RES}/z_{m}_{p}.npy') for p in parts])
old = pd.concat([pd.read_csv(f'{RES}/per_example_{m}_{p}.csv') for p in parts], ignore_index=True)
assert len(z) == len(old) == 5000, (len(z), len(old))
extra = {k: old[k].to_numpy() for k in ('time_s', 'residual_sse') if k in old}
rows, summ = ev.evaluate(m, 'em_final5k', z, extra)
prev = json.load(open(f'{RES}/summary_{m}_{rest[0]}.json'))
summ.update({k: prev[k] for k in ('batch_size', 'lm_iterations', 'hardware') if k in prev})
ev.save(rows, summ, RES)
np.save(f'{RES}/z_{m}_em_final5k.npy', z)
ev.plot_best_worst(m, 'em_final5k', z, os.path.join(RES, 'plots'))
os.makedirs(f'{RES}/parts', exist_ok=True)
for p in rest:
    for f in (f'summary_{m}_{p}.json', f'per_example_{m}_{p}.csv', f'z_{m}_{p}.npy'):
        shutil.move(f'{RES}/{f}', f'{RES}/parts/{f}')
    for f in os.listdir(f'{RES}/plots'):
        if f.startswith(f'{m}_{p}'):
            os.remove(f'{RES}/plots/{f}')
print(m, 'em_final5k', 'R2', summ.get('R2'), 'mae_mag', summ.get('mae_mag'))
