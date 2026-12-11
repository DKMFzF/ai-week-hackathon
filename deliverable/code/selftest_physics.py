"""Самопроверка: JAX-модель = ref.forward_s; LM из старта рядом с истиной восстанавливает параметры."""
import sys, os, time
import jax; jax.config.update('jax_enable_x64', True)
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import physics as ph, ref
D = os.path.expanduser('~/Downloads/case02_data/npy')
lab = np.load(f'{D}/labels_val.npy')[:64]; S = np.load(f'{D}/S_val.npy')[:64]; f = np.load(f'{D}/synth_f.npy')
om = ph.omega(f); z = ph.params_to_z(lab[:, :29], lab[:, 29])
err = max(np.abs(np.asarray(ph.response(z[k], om)) - ref.forward_s(f, ph.to_matrix(lab[k, :29]), lab[k, 29])[:, [0, 1, 1], [0, 0, 1]]).max() for k in range(8))
assert err < 1e-10, err
print(f'forward vs ref: max err {err:.1e}')
s3 = S[:, :, [0, 1, 1], [0, 0, 1]]
rng = np.random.default_rng(0)
for frac in (0.0, 0.1):
    z0 = z + frac * rng.uniform(-1, 1, z.shape)
    t = time.time(); zh, sse = ph.lm_batch(z0, s3, om); dt = time.time() - t
    dz = np.abs(zh - z) * np.r_[ph.HALF, 1]
    print(f'start ±{frac:.0%}: conv(SSE<1e-3) {np.mean(sse < 1e-3):.2f}  median |dx| diag {np.median(dz[:, :12]):.1e} cross {np.median(dz[:, 23:27]):.1e}  '
          f'time {dt:.1f}s for {len(z)} ({dt / len(z) * 1e3:.0f} ms/ex incl. compile)')
zh, _ = ph.lm_batch(np.zeros_like(z), s3, om)       # плохой старт: LM не должен выйти из коробки
assert np.abs(zh).max() <= ph.Z_MAX + 1e-12, np.abs(zh).max()
print(f'start 0: max|z| {np.abs(zh).max():.2f} <= Z_MAX {ph.Z_MAX}')
import homotopy as hm                                   # свёртка с ядром Пуассона = фильтр с потерями α+β (аналитичность S)
wide = np.linspace(-60, 60, 6001)                     # на широкой сетке обрезка пренебрежима — проверяется сама теория
for b in (0.1, 1.0):
    q = ph.z_to_params(z[0])[1]; zb = z[0].copy(); zb[29] = np.log(1 / (1 / q + b * ph.FBW) / ph.Q_REF) / ph.Q_LOGSCALE
    err = np.abs(hm.poisson_kernel(wide, b) @ np.asarray(ph.s0_response(z[0], wide)) - np.asarray(ph.s0_response(zb, wide)))[np.abs(wide) < 2].max()
    assert err < 0.02, (b, err)
    print(f'Poisson kernel β={b} == Q lowered: max err {err:.4f} (|Ω|<2)')
