"""Собирает один самодостаточный скрипт для Kaggle: исходники src/ вшиваются как строки и пишутся на диск при запуске."""
import json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.path.join(HERE, '..', 'src')
out_dir, kid, gpu, minutes, seeds = sys.argv[1], sys.argv[2], sys.argv[3] == 'gpu', sys.argv[4], sys.argv[5:]
files = {n: open(os.path.join(SRC, n)).read() for n in ('ref.py', 'physics.py', 'models.py', 'train_cnn.py')}
script = f'''import os, subprocess, sys
FILES = {files!r}
os.makedirs('/kaggle/working/src', exist_ok=True)
for name, text in FILES.items():
    open(f'/kaggle/working/src/{{name}}', 'w').write(text)
print(subprocess.run('nvidia-smi --query-gpu=name --format=csv', shell=True, capture_output=True, text=True).stdout, flush=True)
import jax
if {gpu!r} and jax.devices()[0].platform != 'gpu':
    print('JAX без GPU, ставлю jax[cuda12]', flush=True)
    subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'jax[cuda12]=={{}}'.format(jax.__version__)], check=False)
r = subprocess.run([sys.executable, '/kaggle/working/src/train_cnn.py', '/kaggle/working/out', '{minutes}', {", ".join(repr(s) for s in seeds)}])
sys.exit(r.returncode)
'''
os.makedirs(out_dir, exist_ok=True)
open(os.path.join(out_dir, 'train_kernel.py'), 'w').write(script)
meta = {'id': f'chert1ck735/{kid}', 'title': kid.replace('-', ' '), 'code_file': 'train_kernel.py',
           'language': 'python', 'kernel_type': 'script', 'is_private': True, 'enable_tpu': False,
        'enable_internet': True, 'dataset_sources': [], 'kernel_sources': [], 'competition_sources': [], 'model_sources': []}
meta['enable_gpu'] = gpu
if gpu:
    meta['machine_shape'] = 'NvidiaTeslaT4'
json.dump(meta, open(os.path.join(out_dir, 'kernel-metadata.json'), 'w'), indent=1)
print('built', out_dir)
