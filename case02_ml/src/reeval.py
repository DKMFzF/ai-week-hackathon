"""Пересчитать оценку по сохранённым параметрам без повторной оптимизации: python reeval.py METHOD SPLIT"""
import sys, json
import numpy as np, pandas as pd
import evaluate as ev
from run_methods import RES
m, s = sys.argv[1], sys.argv[2]
old = pd.read_csv(f'{RES}/per_example_{m}_{s}.csv')
extra = {k: old[k].to_numpy() for k in ('time_s', 'residual_sse', 'converged') if k in old}
prev = json.load(open(f'{RES}/summary_{m}_{s}.json'))
rows, summ = ev.evaluate(m, s, np.load(f'{RES}/z_{m}_{s}.npy'), extra)
summ.update({k: prev[k] for k in ('batch_size', 'lm_iterations', 'hardware') if k in prev})
ev.save(rows, summ, RES)
print(m, s, 'median diag', summ.get('median_mae_diagonal'))
