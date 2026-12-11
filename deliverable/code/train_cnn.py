"""Обучение CNN на сгенерированных на лету примерах. Запуск: python train_cnn.py OUT_DIR MINUTES_PER_SEED SEEDS...

Данные кейса не нужны: примеры генерируются в диапазонах синтетики. Валидация — фиксированный
сгенерированный набор (seed 12345); проверка на файлах val организатора выполняется отдельно, локально.
"""
import sys, os, time, json, csv
import numpy as np
import jax
import jax.numpy as jnp
import optax
import models as md

BATCH, LR, VAL_N = 512, 1e-3, 8192
LOG_EVERY = int(os.environ.get("LOG_EVERY", 500))
BASIN = 0.1                                                   # |dz| < 0.1 — область сходимости LM (проверено)


def val_stats(params, model, xv, zv):
    pred = jnp.concatenate([model.apply(params, xv[i:i + 2048]) for i in range(0, len(xv), 2048)])
    err = np.abs(np.asarray(pred - zv))
    out = {g: float(err[:, s].mean()) for g, s in md.ph.GROUPS.items()}
    out['basin'] = float(np.mean(err.max(1) < BASIN))
    return out


def train(seed, minutes, out_dir, xv, zv):
    model = md.CNN()
    key = jax.random.PRNGKey(seed)
    params = model.init(key, xv[:2])
    gen = jax.jit(lambda k: md.make_batch(k, BATCH))

    def loss_fn(p, x, z):
        return optax.huber_loss(model.apply(p, x), z, delta=0.1).mean()

    def make_step(tx):
        @jax.jit
        def step(p, s, k):
            x, z = gen(k)
            l, g = jax.value_and_grad(loss_fn)(p, x, z)
            u, s = tx.update(g, s, p)
            return optax.apply_updates(p, u), s, l
        return step

    probe_tx = optax.adam(LR)
    probe = make_step(probe_tx)
    p, s = params, probe_tx.init(params)
    p, s, l = probe(p, s, key); l.block_until_ready()          # компиляция
    t = time.time()
    for i in range(50):
        p, s, l = probe(p, s, jax.random.fold_in(key, 10_000_000 + i))
    l.block_until_ready()
    steps = max(200, int(minutes * 60 / ((time.time() - t) / 50) * 0.95))
    sched = optax.warmup_cosine_decay_schedule(0.0, LR, min(2000, steps // 10), steps, LR * 1e-3)
    tx = optax.chain(optax.clip_by_global_norm(1.0), optax.adamw(sched, weight_decay=1e-5))
    step = make_step(tx)
    s, log, t0 = tx.init(params), [], time.time()
    print(f'seed {seed}: {steps} steps planned', flush=True)
    for i in range(steps):
        params, s, l = step(params, s, jax.random.fold_in(key, i))
        if (i + 1) % LOG_EVERY == 0 or i + 1 == steps:
            row = {'seed': seed, 'step': i + 1, 'minutes': round((time.time() - t0) / 60, 2), 'loss': float(l), **val_stats(params, model, xv, zv)}
            log.append(row); print(json.dumps(row), flush=True)
    md.save_params(f'{out_dir}/cnn_seed{seed}.npz', params)
    return log, time.time() - t0


if __name__ == '__main__':
    out_dir, minutes, seeds = sys.argv[1], float(sys.argv[2]), [int(s) for s in sys.argv[3:]]
    os.makedirs(out_dir, exist_ok=True)
    print('devices', jax.devices(), flush=True)
    xv, zv = jax.jit(lambda k: md.make_batch(k, VAL_N))(jax.random.PRNGKey(12345))
    logs, meta = [], {}
    for sd in seeds:
        log, sec = train(sd, minutes, out_dir, xv, zv)
        logs += log; meta[f'seed{sd}_train_seconds'] = sec
        with open(f'{out_dir}/train_log.csv', 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=list(logs[0])); w.writeheader(); w.writerows(logs)
        json.dump({**meta, 'device': str(jax.devices()[0]), 'batch': BATCH, 'lr': LR}, open(f'{out_dir}/train_meta.json', 'w'), indent=1)
