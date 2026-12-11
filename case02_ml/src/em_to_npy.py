"""ЭД-набор: 6 zip -> em_S.npy (N,2001,2,2) complex128, em_f.npy, em_geom.npy, em_ids.json."""
import sys, zipfile, re, json, glob, os
import numpy as np
src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)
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

S, G, ids, f_ref = [], [], [], None
geom_keys = None
for zp in sorted(glob.glob(os.path.join(src, '*.zip'))):
    z = zipfile.ZipFile(zp)
    for n in sorted(x for x in z.namelist() if x.endswith('.s2p')):
        f, s, p = parse(z.read(n).decode('utf-8-sig'))
        if f_ref is None: f_ref = f
        if f.shape != f_ref.shape or np.abs(f - f_ref).max() > 1.0:
            raise ValueError(f'другая частотная сетка: {zp}:{n}')
        if not np.isfinite(s).all(): raise ValueError(f'NaN/Inf: {zp}:{n}')
        num = {k: float(v) for k, v in p.items() if re.fullmatch(r'-?[\d.eE+-]+', v.strip())}
        geom_keys = geom_keys or sorted(num)
        G.append([num.get(k, np.nan) for k in geom_keys]); S.append(s)
        ids.append(f'{os.path.basename(zp)}/{n}')
S = np.stack(S); G = np.array(G)
np.save(f'{out}/em_S.npy', S); np.save(f'{out}/em_f.npy', f_ref); np.save(f'{out}/em_geom.npy', G)
json.dump({'ids': ids, 'geom_keys': geom_keys}, open(f'{out}/em_ids.json', 'w'), ensure_ascii=False)
print('EM', S.shape, 'f', f_ref[0], f_ref[-1], 'geom', G.shape, geom_keys)
print('unique ids', len(set(ids)), 'S12-S21 max', np.abs(S[:, :, 0, 1] - S[:, :, 1, 0]).max(),
      'max sv', np.linalg.svd(S, compute_uv=False).max())
