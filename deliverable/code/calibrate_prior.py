"""σ для MAP-априора M3 — только по выборкам разработки (synth_dev, em_dev):
sigma_z — RMSE CNN по каждому параметру (z) на synth_dev; sigma_s — средний квадрат невязки на точку после M2."""
import json
import numpy as np
import pandas as pd
import physics as ph, data as dt
from run_methods import WEIGHTS, RES, cnn_predict
d = dt.load('synth_dev')
z_true = ph.params_to_z(d['labels'][:, :29], d['labels'][:, 29])
preds = np.stack([cnn_predict(s, dt.cnn_inputs(d['S'], d['f'])) for s in (0, 1, 2)])
sigma_z = np.sqrt(np.mean((preds - z_true) ** 2, axis=(0, 1)))
json.dump({'sigma_z': sigma_z.tolist(), 'source': 'synth_dev, 3 seeds'}, open(f'{WEIGHTS}/sigma_z.json', 'w'), indent=1)
out = {}
for split, key in (('synth_dev', 'synth'), ('em_dev', 'em')):
    rows = pd.read_csv(f'{RES}/per_example_M2_{split}.csv')
    n_res = 2 * 3 * len(dt.load(split)['f'])
    out[key] = float(np.median(rows['residual_sse']) / n_res)
json.dump(out, open(f'{WEIGHTS}/sigma_s.json', 'w'), indent=1)
print('sigma_z', sigma_z.round(4).tolist()); print('sigma_s', out)
