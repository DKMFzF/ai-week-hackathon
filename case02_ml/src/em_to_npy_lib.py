"""ЭД-набор: 6 zip -> em_S.npy (N,2001,2,2) complex128, em_f.npy, em_geom.npy, em_ids.json."""
import sys, zipfile, re, json, glob, os
import numpy as np


UNIT = {'HZ': 1., 'KHZ': 1e3, 'MHZ': 1e6, 'GHZ': 1e9}

def parse(text):
    lines = text.splitlines()
    params = {}
    m = re.search(r'^!\s*Parameters\s*=\s*\{([^}]*)\}', text, re.M)
    if m:
        params = dict(x.strip().split('=', 1) for x in m.group(1).split(';') if x.strip())
    opt = next(l for l in lines if l.startswith('#')).split()
    if opt[2].upper() != 'S' or opt[3].upper() != 'RI':
        raise ValueError(f'неожиданный формат: {opt}')
    data = np.array(' '.join(l for l in lines if l and l[0] not in '!#').split(), dtype=float).reshape(-1, 9)
    f = data[:, 0] * UNIT[opt[1].upper()]
    c = data[:, 1::2] + 1j * data[:, 2::2]              # S11 S21 S12 S22
    s = np.stack([np.stack([c[:, 0], c[:, 2]], -1), np.stack([c[:, 1], c[:, 3]], -1)], 1)  # s[:,i,j]
    return f, s, params

