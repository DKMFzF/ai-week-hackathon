"""Кейс 02. Закрытая проверка: прогон CNN + TRF по двум выборкам.

Файл кладётся рядом с inference.py, model.py, parameter_info.py,
case02_reference.py; веса - weights/model.pth (как ожидает inference.py).

Запуск (из этого каталога):
    python run_closed_test.py ^
        --synthetic "D:\\test\\synthetic\\test" ^
        --electrodynamic "D:\\test\\electrodynamic\\test" ^
        --out closed_test_results

Быстрая проверка на 5 файлах каждой выборки:   добавьте  --limit 5
Прерванный прогон продолжается с того же места (готовые файлы пропускаются);
чтобы пересчитать всё заново, добавьте --no-resume.

Что делает программа
--------------------
Каждый файл обрабатывается независимо от одного и того же зафиксированного
состояния (веса загружаются один раз, между примерами ничего не накапливается):
  1. чтение S2P (ref.read_s2p; частоты в Гц);
  2. если точек не 256 (электродинамика, 2001 точка) - комплексные S
     интерполируются кубическим сплайном на 256 равномерных частот того же
     диапазона: сеть и inference.py рассчитаны на 256 точек;
  3. CNN даёт начальное приближение, scipy least_squares (TRF) его уточняет
     (inference.refine_single, те же max_nfev и prior_weight, что в ноутбуке);
  4. M (14x14), Q_u -> прямой расчёт ref.forward_s на ИСХОДНОЙ сетке файла.
На вход алгоритма идут только частоты и S-параметры; имя файла нужно лишь для
сопоставления результатов.

Критерии сбоя (§7.2): нет результата, неверная размерность, NaN/Inf, Q_u <= 0,
нарушение структуры M (проверяет ref.validate_parameters).
"""
import argparse
import csv
import hashlib
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch
from scipy.interpolate import CubicSpline

import case02_reference as ref
import inference as inf
from model import decode_parameters

HERE = Path(__file__).resolve().parent
GRID_POINTS = inf.EXPECTED_FREQUENCIES      # 256: вход сети
EXPECTED_N = 1000
TIME_KEYS = ('preprocess_s', 'cnn_s', 'refine_s', 'forward_s', 'total_s')

try:
    sys.stdout.reconfigure(encoding='utf-8')
except Exception:                                    # noqa: BLE001
    pass


# --------------------------------------------------------------------------
# Обработка одного файла
# --------------------------------------------------------------------------
def check_input(f_hz, s):
    if s.ndim != 3 or s.shape[1:] != (2, 2) or len(f_hz) != len(s):
        raise ValueError('INVALID_S2P_FILE: ожидается двухпортовый файл')
    if not np.isfinite(f_hz).all() or not np.isfinite(s).all():
        raise ValueError('INVALID_S2P_FILE: NaN/Inf во входных данных')
    if np.any(f_hz <= 0) or np.any(np.diff(f_hz) <= 0):
        raise ValueError('INVALID_FREQUENCY_GRID: частоты должны строго возрастать')


def to_model_grid(f_hz, s):
    """Привести данные к 256 точкам (если нужно). Исходные f_hz, s не меняются."""
    if len(f_hz) == GRID_POINTS:
        return f_hz, s
    f_new = np.linspace(f_hz[0], f_hz[-1], GRID_POINTS)
    return f_new, CubicSpline(f_hz, s, axis=0)(f_new)


def to_tensors(f_hz, s):
    """Те же каналы и порядок, что в inference.prepare_s2p_input."""
    x_np = np.stack([s[:, 0, 0].real, s[:, 0, 0].imag,
                     s[:, 1, 0].real, s[:, 1, 0].imag,
                     s[:, 0, 1].real, s[:, 0, 1].imag,
                     s[:, 1, 1].real, s[:, 1, 1].imag], axis=0)
    x = torch.as_tensor(x_np, dtype=torch.float32).unsqueeze(0)
    f = torch.as_tensor(f_hz, dtype=torch.float64).unsqueeze(0)
    return x, f


def process_file(path, model, y_mean, y_std, max_nfev, prior_weight):
    t0 = time.perf_counter()
    f_hz, s = ref.read_s2p(path)
    check_input(f_hz, s)
    f_m, s_m = to_model_grid(f_hz, s)
    x, f_t = to_tensors(f_m, s_m)
    t1 = time.perf_counter()

    with torch.inference_mode():
        pred = model(x)
    if not torch.isfinite(pred).all():
        raise ValueError('PREDICTION_ERROR: CNN вернула NaN/Inf')
    t2 = time.perf_counter()

    opt = inf.refine_single(prediction_norm=pred[0], x=x, f_hz=f_t, y_mean=y_mean,
                            y_std=y_std, max_nfev=max_nfev, prior_weight=prior_weight)
    params = np.asarray(opt['params'], dtype=np.float64)
    t3 = time.perf_counter()

    m, q = decode_parameters(params)
    ref.validate_parameters(m, q)
    s_pred = ref.forward_s(f_hz, m, q)               # на ИСХОДНОЙ сетке файла
    if s_pred.shape != s.shape or not np.isfinite(s_pred).all():
        raise ValueError('NON_FINITE_RESULT: неверная форма или NaN/Inf в S')
    t4 = time.perf_counter()

    m_vec = np.array([m[i, j] for i, j in ref.POSITIONS])
    return {
        'f_hz': f_hz, 's_true': s, 's_pred': s_pred, 'm': m, 'm_vec': m_vec, 'q': q,
        'opt_success': bool(opt['success']), 'nfev': int(opt['nfev']),
        'initial_loss': float(opt['initial_loss']), 'final_loss': float(opt['final_loss']),
        'times': np.array([t1-t0, t2-t1, t3-t2, t4-t3, t4-t0]),
    }


# --------------------------------------------------------------------------
# Прогон выборки с возобновлением
# --------------------------------------------------------------------------
def run_set(name, in_dir, out_dir, model, y_mean, y_std, args):
    in_dir, out_dir = Path(in_dir), Path(out_dir)
    cache, fail_dir = out_dir/'per_file', out_dir/'failures'
    cache.mkdir(parents=True, exist_ok=True)
    fail_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(p for p in in_dir.iterdir() if p.suffix.lower() == '.s2p')
    if not files:
        raise FileNotFoundError(f'В {in_dir} нет .s2p файлов')
    if args.limit:
        files = files[:args.limit]
    elif len(files) != EXPECTED_N:
        print(f'ВНИМАНИЕ: в {in_dir} найдено {len(files)} файлов, ожидалось {EXPECTED_N}')
    print(f'\n=== {name}: {len(files)} файлов ===', flush=True)

    t_start, done_new = time.perf_counter(), 0
    for k, path in enumerate(files, 1):
        npz, fail = cache/f'{path.stem}.npz', fail_dir/f'{path.stem}.json'
        if args.resume and npz.exists():
            continue
        try:
            r = process_file(path, model, y_mean, y_std, args.max_nfev, args.prior_weight)
            np.savez_compressed(npz, **{key: r[key] for key in (
                'f_hz', 's_true', 's_pred', 'm', 'm_vec', 'q', 'opt_success',
                'nfev', 'initial_loss', 'final_loss', 'times')})
            if fail.exists():
                fail.unlink()
        except Exception as exc:                                     # noqa: BLE001
            if npz.exists():
                npz.unlink()
            fail.write_text(json.dumps({'file': path.name,
                                        'reason': f'{type(exc).__name__}: {exc}'},
                                       ensure_ascii=False), encoding='utf-8')
        done_new += 1
        if done_new % 10 == 0 or k == len(files):
            el = time.perf_counter() - t_start
            eta = el/done_new*(len(files)-k)
            print(f'  {k}/{len(files)}  прошло {el/60:.1f} мин, осталось ~{eta/60:.1f} мин', flush=True)
    return files


# --------------------------------------------------------------------------
# Сборка результатов, метрики, графики
# --------------------------------------------------------------------------
def summarize_times(arr):
    out = {}
    for i, key in enumerate(TIME_KEYS):
        v = arr[:, i]
        out[key] = {'mean': float(v.mean()), 'median': float(np.median(v)),
                    'p95': float(np.percentile(v, 95)), 'max': float(v.max())}
    return out


def assemble(name, files, out_dir):
    out_dir = Path(out_dir)
    cache, fail_dir = out_dir/'per_file', out_dir/'failures'
    ok, failures, rows = [], [], []
    for p in files:
        npz, fail = cache/f'{p.stem}.npz', fail_dir/f'{p.stem}.json'
        if npz.exists():
            ok.append((p, dict(np.load(npz))))
        else:
            reason = (json.loads(fail.read_text(encoding='utf-8'))['reason']
                      if fail.exists() else 'NO_RESULT: файл не обработан')
            failures.append((p.name, reason))

    report = {'set': name, 'n_total': len(files), 'n_success': len(ok),
              'n_failed': len(failures)}
    with open(out_dir/'failures.csv', 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.writer(fh)
        w.writerow(['file', 'reason'])
        w.writerows(failures)
    report['failure_reasons'] = sorted({r for _, r in failures})
    if not ok:
        return report

    names = np.array([p.name for p, _ in ok])
    stack = lambda key: np.array([d[key] for _, d in ok])            # noqa: E731
    # Результаты: файл results.npz (описание формата - FORMAT.md)
    try:
        f_all = stack('f_hz')
        s_pred, s_true = stack('s_pred'), stack('s_true')
    except ValueError:
        raise RuntimeError(f'{name}: в выборке разные частотные сетки - '
                           'метрики по массиву (N, F, 2, 2) не определены')
    np.savez_compressed(out_dir/'results.npz', file_names=names, m=stack('m'),
                        m_vec=stack('m_vec'), q=stack('q'), f_hz=f_all, s_pred=s_pred)

    with open(out_dir/'manifest.csv', 'w', newline='', encoding='utf-8-sig') as fh:
        w = csv.writer(fh)
        w.writerow(['index_in_results_npz', 'file', 'q_u', 'lsq_converged', 'nfev',
                    'loss_before', 'loss_after'] + list(TIME_KEYS))
        for i, (p, d) in enumerate(ok):
            w.writerow([i, p.name, float(d['q']), bool(d['opt_success']), int(d['nfev']),
                        float(d['initial_loss']), float(d['final_loss'])]
                       + [float(t) for t in d['times']])

    report['grid_points'] = int(s_pred.shape[1])
    report['response_metrics'] = ref.response_metrics(s_true, s_pred)   # R², magnitude MAE
    report['lsq_converged_share'] = float(np.mean([bool(d['opt_success']) for _, d in ok]))
    report['time_per_example_s'] = summarize_times(stack('times'))

    # лучший и худший примеры по суммарной квадратичной ошибке комплексных S11, S21, S22
    diff = (s_pred - s_true)[..., [0, 1, 1], [0, 0, 1]]
    sq = np.sum(np.abs(diff)**2, axis=(1, 2))
    order = np.argsort(sq)
    best, worst = int(order[0]), int(order[-1])
    report['best_example'] = {'file': str(names[best]), 'sq_error': float(sq[best])}
    report['worst_example'] = {'file': str(names[worst]), 'sq_error': float(sq[worst])}
    report['sq_error_quantiles'] = {f'p{p}': float(np.percentile(sq, p)) for p in (50, 90, 99)}
    for tag, idx in (('best', best), ('worst', worst)):
        plot_example(out_dir/f'{tag}_example.png', f'{name}: {names[idx]} ({tag})',
                     f_all[idx], s_true[idx], s_pred[idx])
    return report


def plot_example(path, title, f_hz, s_true, s_pred):
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except ImportError:
        print('matplotlib не установлен - графики пропущены')
        return
    fig, axes = plt.subplots(2, 3, figsize=(15, 7), sharex=True)
    for col, (label, (a, b)) in enumerate({'S11': (0, 0), 'S21': (1, 0), 'S22': (1, 1)}.items()):
        for s, lab, ls in ((s_true, 'исходные', '-'), (s_pred, 'восстановленные', '--')):
            axes[0, col].plot(f_hz/1e9, 20*np.log10(np.maximum(np.abs(s[:, a, b]), 1e-6)), ls, label=lab)
            axes[1, col].plot(f_hz/1e9, np.angle(s[:, a, b]), ls, label=lab)
        axes[0, col].set_title(label)
        axes[0, col].set_ylabel('|S|, дБ')
        axes[1, col].set_ylabel('фаза, рад')
        axes[1, col].set_xlabel('частота, ГГц')
        for r in (0, 1):
            axes[r, col].grid(alpha=.3)
    axes[0, 0].legend()
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------
# Версии, оборудование, текстовые файлы
# --------------------------------------------------------------------------
def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


def environment():
    import scipy
    import skrf
    info = {'python': sys.version.split()[0], 'platform': platform.platform(),
            'processor': platform.processor(), 'cpu_count': os.cpu_count(),
            'torch': torch.__version__, 'torch_threads': torch.get_num_threads(),
            'device': str(inf.DEVICE), 'numpy': np.__version__, 'scipy': scipy.__version__,
            'scikit-rf': skrf.__version__}
    try:
        import psutil
        info['ram_gb'] = round(psutil.virtual_memory().total/2**30, 1)
    except ImportError:
        pass
    return info


def code_versions():
    files = [HERE/'run_closed_test.py', HERE/'inference.py', HERE/'model.py',
             HERE/'parameter_info.py', HERE/'case02_reference.py', inf.CHECKPOINT_PATH]
    return {p.name: sha256(p) for p in files if p.exists()}


FORMAT_TEXT = """# Формат результатов

Для каждой выборки (`synthetic/`, `electrodynamic/`) в каталоге результатов лежат:

| Файл | Содержание |
|---|---|
| `results.npz` | массивы только по успешным примерам, строка i соответствует i-му имени |
| `manifest.csv` | соответствие: `index_in_results_npz` <-> исходное имя S2P, Q_u, время этапов, сходимость |
| `failures.csv` | имена файлов с неуспешной обработкой и причина |
| `per_file/<имя>.npz` | то же по одному файлу + входные S (`s_true`) |
| `best_example.png`, `worst_example.png` | графики лучшего и худшего примера (по суммарной квадратичной ошибке S11, S21, S22) |
| `report.json`, `../report.md` | метрики, время, оборудование, версии, контрольные суммы |

Массивы `results.npz` (N - число успешных примеров, F - 256 для синтетики, 2001 для электродинамики):

* `file_names` (N,) - исходные имена S2P (например `hidden_000000.s2p`);
* `m` (N, 14, 14) float64 - вещественная симметричная матрица связи; узлы 1-12 - резонаторы,
  13 и 14 - порты; структурные нули сохранены; знаки коэффициентов сохранены;
* `m_vec` (N, 29) float64 - независимые элементы в порядке §3.1 (индексы с 1):
  (1,1)...(12,12); (1,2),(2,3)...(11,12); (2,11),(3,10),(4,9),(5,8); (1,13),(12,14);
* `q` (N,) float64 - ненагруженная добротность Q_u (> 0), общая для 12 резонаторов;
* `f_hz` (N, F) float64 - частоты исходной сетки файла в **герцах** (в электродинамических
  S2P они записаны в ГГц; здесь уже переведены);
* `s_pred` (N, F, 2, 2) complex128 - восстановленные S-параметры на исходной сетке:
  `s_pred[n, k, 0, 0]` = S11, `[..., 1, 0]` = S21, `[..., 0, 1]` = S12, `[..., 1, 1]` = S22.
  Расчёт: `case02_reference.forward_s` (§4) с постоянными портовых участков из приложения;
  комплексные числа - обычный numpy complex128 (Re + 1j*Im), без сопряжения.

Чтение: `d = numpy.load("results.npz")`; `d["m"][i]`, `d["q"][i]`, `d["s_pred"][i]`.
"""


def write_report_md(path, reports, env, versions, extra):
    L = ['# Отчёт о прогоне (закрытая проверка, кейс 02)', '',
         '## Метод и настройки', '',
         '- CNN (`FilterCNN`, 1,22 млн параметров) даёт начальное приближение, затем '
         'scipy `least_squares` (TRF), `max_nfev={max_nfev}`, `prior_weight={prior_weight}`.'.format(**extra),
         '- Электродинамика (2001 точка): вход интерполирован кубическим сплайном на 256 точек '
         'того же диапазона; восстановленные S рассчитаны на исходной сетке 2001 точка.',
         '- Каждый пример обрабатывается независимо из одного зафиксированного состояния '
         '(веса загружены один раз). Случайность в инференсе не используется.', '',
         '## Результаты', '',
         '| Выборка | Успешно из | R² (комплексный) | MAE модуля | Лучший пример (сум. кв. ошибка) | Худший пример (сум. кв. ошибка) |',
         '|---|---|---|---|---|---|']
    for r in reports:
        if 'response_metrics' not in r:
            L.append(f"| {r['set']} | {r['n_success']} из {r['n_total']} | - | - | - | - |")
            continue
        m = r['response_metrics']
        r2 = 'не определён' if m['r2'] is None else f"{m['r2']:.6f}"
        L.append(f"| {r['set']} | {r['n_success']} из {r['n_total']} | {r2} | {m['magnitude_mae']:.3e} | "
                 f"{r['best_example']['file']} ({r['best_example']['sq_error']:.2e}) | "
                 f"{r['worst_example']['file']} ({r['worst_example']['sq_error']:.2e}) |")
    L += ['', 'Метрики посчитаны по успешным примерам (`ref.response_metrics`, S11, S21, S22).', '',
          '## Время на один пример, с (1 прогон, последовательно, батч = 1)', '',
          '| Выборка | Предобработка (чтение, интерполяция) | CNN | Уточнение TRF | Прямой расчёт | Всего, среднее | Всего, медиана | Всего, max |',
          '|---|---|---|---|---|---|---|---|']
    for r in reports:
        t = r.get('time_per_example_s')
        if t:
            L.append(f"| {r['set']} | {t['preprocess_s']['mean']:.4f} | {t['cnn_s']['mean']:.4f} | "
                     f"{t['refine_s']['mean']:.3f} | {t['forward_s']['mean']:.4f} | {t['total_s']['mean']:.3f} | "
                     f"{t['total_s']['median']:.3f} | {t['total_s']['max']:.3f} |")
    L += ['', '- Время загрузки модели и весов (один раз, в примерах не учтено): '
          f"**{extra['model_load_s']:.2f} с**.",
          '- Среднее арифметическое по всем успешным примерам; повторов одного примера не делали.',
          f"- Время подготовки метода (обучение): {extra['train_info']}", '',
          '## Сбои', '']
    for r in reports:
        L.append(f"- {r['set']}: {r['n_failed']} из {r['n_total']}"
                 + (': ' + '; '.join(r['failure_reasons']) if r['failure_reasons'] else ''))
    L += ['', '## Оборудование и версии', '']
    L += [f'- {k}: {v}' for k, v in env.items()]
    L += ['', '## Контрольные суммы SHA-256 (фиксация версии)', '']
    L += [f'- `{k}`: `{v}`' for k, v in versions.items()]
    L += ['', '## Анализ причин ошибок', '',
          '_Заполняется по графикам `best_example.png` / `worst_example.png` и таблице '
          '`manifest.csv` (колонки `loss_before`, `loss_after`, `lsq_converged`) после прогона._', '']
    Path(path).write_text('\n'.join(L), encoding='utf-8')


# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--synthetic', type=Path, required=True, help='каталог synthetic/test')
    ap.add_argument('--electrodynamic', type=Path, required=True, help='каталог electrodynamic/test')
    ap.add_argument('--out', type=Path, default=HERE/'closed_test_results')
    ap.add_argument('--max-nfev', type=int, default=100)
    ap.add_argument('--prior-weight', type=float, default=1e-4)
    ap.add_argument('--limit', type=int, default=0, help='только первые N файлов (проверка запуска)')
    ap.add_argument('--no-resume', dest='resume', action='store_false')
    ap.add_argument('--threads', type=int, default=0, help='torch.set_num_threads (0 - по умолчанию)')
    ap.add_argument('--train-info', default='не измеряется этим скриптом - указать вручную '
                    '(время обучения, оборудование, число эпох)')
    args = ap.parse_args()

    if args.threads:
        torch.set_num_threads(args.threads)
    torch.manual_seed(0)
    np.random.seed(0)

    t0 = time.perf_counter()
    model, y_mean, y_std = inf.load_model()
    model_load_s = time.perf_counter() - t0
    # прогрев: первый вызов torch/scipy медленнее остальных
    f_w = np.linspace(12.627912e9, 12.832914e9, GRID_POINTS)
    with torch.inference_mode():
        model(torch.zeros(1, 8, GRID_POINTS))

    args.out.mkdir(parents=True, exist_ok=True)
    reports = []
    for name, in_dir in (('synthetic', args.synthetic), ('electrodynamic', args.electrodynamic)):
        out_dir = args.out/name
        files = run_set(name, in_dir, out_dir, model, y_mean, y_std, args)
        rep = assemble(name, files, out_dir)
        (out_dir/'report.json').write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding='utf-8')
        reports.append(rep)
        print(json.dumps({k: rep[k] for k in ('n_success', 'n_failed', 'response_metrics') if k in rep},
                         ensure_ascii=False))

    env, versions = environment(), code_versions()
    extra = {'max_nfev': args.max_nfev, 'prior_weight': args.prior_weight,
             'model_load_s': model_load_s, 'train_info': args.train_info}
    (args.out/'FORMAT.md').write_text(FORMAT_TEXT, encoding='utf-8')
    (args.out/'report.json').write_text(json.dumps(
        {'sets': reports, 'environment': env, 'sha256': versions, **extra}, ensure_ascii=False, indent=2),
        encoding='utf-8')
    write_report_md(args.out/'report.md', reports, env, versions, extra)
    print(f'\nГотово. Результаты и отчёт: {args.out}')


if __name__ == '__main__':
    main()