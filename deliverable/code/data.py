"""Загрузка подготовленных .npy и входы для CNN.

Выборки (фиксированы, seed 42):
  synth_dev  — первые 1000 примеров val организатора (выбор и настройка методов)
  synth_test — открытый test (1000), финальная проверка, один раз
  em_dev     — 1000 вариантов ЭД из 5000 для разработки
  em_hold    — 1000 вариантов ЭД, отложены для финальной проверки
"""
import os, json
import numpy as np
import physics as ph
import models as md

DATA = os.environ.get('CASE02_DATA', os.path.expanduser('~/Downloads/case02_data/npy'))
EM_SEED = 42
N_DEV = int(os.environ.get('CASE02_NDEV', 1000))         # только для отладки; по умолчанию 1000


def em_split():
    perm = np.random.default_rng(EM_SEED).permutation(6000)
    return {'em_dev_pool': perm[:5000], 'em_dev': perm[:N_DEV], 'em_hold': perm[5000:],
            'em_rest4k': perm[1000:5000],          # не участвовали в разработке; вместе с em_hold -> em_final5k
            'em_final5k': perm[1000:],
            **{f'em_r{k + 1}': perm[1000 * (k + 1):1000 * (k + 2)] for k in range(4)}}   # em_rest4k по 1000 — для параллельных ноутбуков


def load(split):
    """-> dict(f, S (N,F,2,2), ids, labels (N,30) или None)."""
    if split in ('synth_dev', 'synth_test'):
        name = 'val' if split == 'synth_dev' else 'test'
        S = np.load(f'{DATA}/S_{name}.npy', mmap_mode='r')[:N_DEV]
        ids = json.load(open(f'{DATA}/names_{name}.json'))[:N_DEV]
        return {'f': np.load(f'{DATA}/synth_f.npy'), 'S': np.array(S), 'ids': ids,
                'labels': np.load(f'{DATA}/labels_{name}.npy')[:N_DEV]}
    idx = em_split()[split]
    names = json.load(open(f'{DATA}/em_ids.json'))['ids']
    return {'f': np.load(f'{DATA}/em_f.npy'), 'S': np.array(np.load(f'{DATA}/em_S.npy', mmap_mode='r')[idx]),
            'ids': [names[i] for i in idx], 'labels': None}


def s3(S):
    return S[:, :, [0, 1, 1], [0, 0, 1]]


def cnn_inputs(S, f):
    """Снять участки портов (известны), привести к сетке синтетики (комплексная линейная интерполяция)."""
    s0 = s3(S) / ph.port_d2(ph.omega(f))[None, :, None]
    if len(f) != md.N_FREQ or np.abs(f - md.F_SYNTH).max() > 1.0:
        s0 = np.stack([np.interp(md.F_SYNTH, f, s0[n, :, c].real) + 1j * np.interp(md.F_SYNTH, f, s0[n, :, c].imag)
                       for n in range(len(s0)) for c in range(3)]).reshape(len(s0), 3, -1).transpose(0, 2, 1)
    return np.concatenate([s0.real, s0.imag], -1).astype(np.float32)
