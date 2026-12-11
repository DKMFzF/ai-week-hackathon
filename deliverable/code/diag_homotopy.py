"""Диагностика гомотопии на ЭД (только em_dev — разработка): на какой стадии решение уходит от M2 и на границу коробки.

Запуск: python diag_homotopy.py [N]. Печатает остаток M2 в полосе/вне полосы и состояние после каждой стадии
для трёх расписаний β. Финальные сплиты не трогает.
"""
import sys
import time
import numpy as np
import run_methods as rm          # включает float64
import jax
import jax.numpy as jnp
import physics as ph
import data as dt
import homotopy as hm

N = int(sys.argv[1]) if len(sys.argv) > 1 else 100
SCHEDULES = {'A (1, .3, .1, 0) — как в M4': hm.BETAS, 'B (.3, .1, 0)': (0.3, 0.1, 0.0), 'C (.1, .03, 0)': (0.1, 0.03, 0.0)}

d = dt.load('em_dev')
S, f = d['S'][:N], d['f']
om, s3 = ph.omega(f), dt.s3(S)
inb = np.abs(om) <= 1.0
print(f'em_dev N={N}  F={len(om)}  Ω [{om.min():.2f}; {om.max():.2f}]  точек в полосе |Ω|<=1: {inb.sum()}', flush=True)

resp = jax.jit(jax.vmap(ph.response, in_axes=(0, None)))


def residual(z):
    r = s3 - np.asarray(resp(jnp.asarray(z), jnp.asarray(om)))
    return (np.abs(r) ** 2).sum((1, 2)), r


def on_bound(z):
    return (np.abs(z) >= ph.Z_MAX - 1e-3).mean()


z0 = rm.cnn_predict(0, dt.cnn_inputs(S, f))
t = time.time()
z2, _ = rm.lm(z0, s3, om)
e2, r2 = residual(z2)
print(f'M2 ({time.time() - t:.0f} c): SSE медиана {np.median(e2):.4f}; средний |остаток| в полосе {np.abs(r2[:, inb]).mean():.5f}, '
      f'вне полосы {np.abs(r2[:, ~inb]).mean():.5f}; на границе {on_bound(z2):.3f}', flush=True)


C = rm.CHUNK          # пакеты как в run_methods (память: якобиан на 2001 точке)


def run_schedule(name, betas):
    z = np.asarray(z0)
    for b in betas:
        if b == 0:
            z = np.concatenate([ph.lm_batch(z[i:i + C], s3[i:i + C], om, hm.STAGE_ITER)[0] for i in range(0, N, C)])
        else:
            idx = np.unique(np.linspace(0, len(om) - 1, min(len(om), hm.MAX_POINTS)).round().astype(int))
            kern = hm.poisson_kernel(om[idx], b)
            s0 = s3[:, idx] / ph.port_d2(om[idx])[None, :, None]
            s3k = np.einsum('fg,ngc->nfc', kern, s0)
            z = np.concatenate([np.asarray(hm._stage(jnp.asarray(z[i:i + C]), jnp.asarray(s3k[i:i + C]), jnp.asarray(kern),
                                                    jnp.asarray(om[idx]))) for i in range(0, N, C)])
        e, _ = residual(z)
        print(f'  {name} β={b}: на границе {on_bound(z):.3f}; SSE медиана {np.median(e):.4f}; '
              f'хуже M2 в >2 раза {(e > 2 * e2).mean():.2f}; медиана |z − z_M2| {np.median(np.abs(z - z2)):.3f}', flush=True)


for name, betas in SCHEDULES.items():
    run_schedule(name, betas)
