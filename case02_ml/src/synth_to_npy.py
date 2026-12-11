"""Синтетика: метки всех примеров из zip (только заголовки) + S для test и части val.

labels_{split}.npy  (N,30): 29 элементов в порядке ref.POSITIONS, затем Q
branch_{split}.npy  служебное поле branch (только для анализа, не вход модели)
names_{split}.json  имена файлов в том же порядке
S_{split}.npy       (N,256,2,2) complex128 для test и первых N_VAL_S примеров val
"""
import sys, zipfile, re, json, os
import numpy as np
from multiprocessing import Pool
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref
from em_to_npy_lib import parse

ZIP, OUT = sys.argv[1], sys.argv[2]
N_VAL_S = 20000
FIELDS = [f'M{i+1}_{j+1}' for i, j in ref.POSITIONS] + ['Q']
HDR = re.compile(r'^!\s*Parameters\s*=\s*\{([^}]*)\}', re.M)

def split_of(name):
    for s in ('train', 'val', 'test'):
        if f'/{s}/' in f'/{name}': return s
    return None

_Z = None
def _zip():
    global _Z
    if _Z is None: _Z = zipfile.ZipFile(ZIP)  # каталог на 1 млн записей читаем один раз на процесс
    return _Z

def head_labels(names):
    z = _zip(); rows, br = [], []
    for n in names:
        with z.open(n) as fh: head = fh.read(8192).decode('utf-8-sig', 'replace')
        m = HDR.search(head)
        if m is None: raise ValueError(f'нет Parameters: {n}')
        p = dict(x.strip().split('=', 1) for x in m.group(1).split(';') if x.strip())
        rows.append([float(p[k]) for k in FIELDS]); br.append(p.get('branch', ''))
    return np.array(rows), br

def full_s(names):
    z = _zip(); out = []
    for n in names:
        f, s, _ = parse(z.read(n).decode('utf-8-sig')); out.append(s)
    return f, np.stack(out)

if __name__ == '__main__':
    os.makedirs(OUT, exist_ok=True)
    z = zipfile.ZipFile(ZIP); allnames = z.namelist()
    for n in allnames:
        if n.endswith(('.json', '.csv')):
            open(os.path.join(OUT, os.path.basename(n)), 'wb').write(z.read(n))
    by = {s: sorted(n for n in allnames if n.endswith('.s2p') and split_of(n) == s) for s in ('train', 'val', 'test')}
    print({k: len(v) for k, v in by.items()}, flush=True)
    with Pool() as pool:
        for s, names in by.items():
            chunks = [names[i:i+20000] for i in range(0, len(names), 20000)]
            res = pool.map(head_labels, chunks)
            lab = np.concatenate([r[0] for r in res]); br = sum((r[1] for r in res), [])
            np.save(f'{OUT}/labels_{s}.npy', lab); np.save(f'{OUT}/branch_{s}.npy', np.array(br))
            json.dump(names, open(f'{OUT}/names_{s}.json', 'w'))
            print(s, lab.shape, 'branches', dict(zip(*np.unique(br, return_counts=True))), flush=True)
        for s, k in (('test', None), ('val', N_VAL_S)):
            names = by[s][:k]; chunks = [names[i:i+1000] for i in range(0, len(names), 1000)]
            res = pool.map(full_s, chunks)
            S = np.concatenate([r[1] for r in res]); np.save(f'{OUT}/S_{s}.npy', S)
            np.save(f'{OUT}/synth_f.npy', res[0][0]); print('S', s, S.shape, flush=True)
