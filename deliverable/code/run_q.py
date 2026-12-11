"""Q: обучение голов-уточнителей поверх предсказаний замороженной CNN (seed 0) и кривые обучения.

python run_q.py  ->  ../weights/q_heads.npz, ../results/q_learning_curve.csv
Обучающие примеры — сгенерированные (seed 777) в диапазонах синтетики; оценка — synth_dev (файлы организатора).
"""
import os, time, json
import jax
import numpy as np
import pandas as pd
import jax.numpy as jnp
import models as md, physics as ph, data as dt, quantum as qn
from run_methods import WEIGHTS, RES

SIZES = tuple(int(x) for x in os.environ.get('CASE02_QSIZES', '1000,5000,20000').split(','))
KINDS, GEN_SEED = ('quantum', 'classic', 'linear_only'), 777
BASIN = 0.1


def embed(x, params):
    model = md.CNN()
    fn = jax.jit(lambda a: model.apply(params, a, return_emb=True))
    outs = [fn(jnp.asarray(x[i:i + 500])) for i in range(0, len(x), 500)]
    return np.concatenate([np.asarray(o[0], np.float64) for o in outs]), np.concatenate([np.asarray(o[1], np.float64) for o in outs])


def z_stats(pred, z):
    err = np.abs(pred - z)
    out = {f'zmae_{g}': float(err[:, s].mean()) for g, s in ph.GROUPS.items()}
    out['basin_share'] = float(np.mean(err.max(1) < BASIN))
    return out


def main():
    params = md.load_params(f'{WEIGHTS}/cnn_seed0.npz')
    xg, zg = md.make_batch(jax.random.PRNGKey(GEN_SEED), max(SIZES))
    q_tr = embed(np.asarray(xg), params)[0].astype(np.float32)          # вход голов — предсказание CNN
    z_tr = np.asarray(zg, np.float32)
    d = dt.load('synth_dev')
    pred_cnn, _ = embed(dt.cnn_inputs(d['S'], d['f']), params)
    z_dev = ph.params_to_z(d['labels'][:, :29], d['labels'][:, 29])
    q_dev = pred_cnn.astype(np.float32)
    rows = [{'head': 'cnn_full (M1)', 'train_size': 'генератор', 'block_params': None, 'total_params': None, 'train_s': None,
             **z_stats(pred_cnn, z_dev)}]
    heads = {}
    for n in SIZES:
        for kind in KINDS:
            t = time.time()
            p = qn.train(kind, q_tr[:n], z_tr[:n])
            sec = time.time() - t
            pred = np.asarray(qn.predict(kind, p, jnp.asarray(q_dev)), np.float64)
            rows.append({'head': kind, 'train_size': n, 'block_params': qn.n_block_params(p), 'total_params': qn.n_params(p),
                         'train_s': round(sec, 1), **z_stats(pred, z_dev)})
            print(json.dumps(rows[-1], ensure_ascii=False), flush=True)
            if n == max(SIZES):
                heads.update({f'{kind}/{k}': np.asarray(v) for k, v in p.items()})
    np.savez(f'{WEIGHTS}/q_heads.npz', **heads)
    pd.DataFrame(rows).to_csv(f'{RES}/q_learning_curve.csv', index=False)


if __name__ == '__main__':
    main()
