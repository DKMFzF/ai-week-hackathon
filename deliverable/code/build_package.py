"""Собирает итоговую папку: python build_package.py OUT_DIR

summary.csv            — одна строка на метод и выборку (для аналитиков)
q_comparison.csv       — квантовая голова против классической (кривые обучения)
details/per_example.csv— все примеры всех методов (длинный формат)
plots/                 — исходные и восстановленные характеристики (лучший/худший пример)
code/                  — исходники и логи обучения для воспроизведения
"""
import sys, os, glob, json, shutil
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get('CASE02_RESULTS', os.path.join(HERE, '..', 'results'))
WEIGHTS = os.environ.get('CASE02_WEIGHTS', os.path.join(HERE, '..', 'weights'))
ORDER_M = ['M0', 'M0h', 'M0hs', 'M1', 'M2', 'M2a', 'M3', 'M4', 'M4s', 'Q', 'Qc', 'Qh', 'Qhs', 'Qch', 'Qchs']
ORDER_S = ['synth_test', 'em_hold', 'em_final5k', 'synth_dev', 'em_dev']
METHOD_RU = {'M0': 'M0: оптимизация из номинала, без ML', 'M0h': 'M0h: оптимизация из номинала + гомотопия (комплексный анализ), без ML',
             'M1': 'M1: только нейросеть (CNN)',
             'M2': 'M2: CNN + уточнение LM', 'M2a': 'M2a: CNN + уточнение Adam (абляция)',
             'M3': 'M3: ансамбль CNN + мультистарт LM + априор', 'M4': 'M4: CNN + гомотопия по комплексной частоте + LM',
             'Q': 'Q: квантовая голова + LM',
             'Qc': 'Qc: классическая голова того же размера + LM',
             'Qh': 'Qh: квантовая голова + гомотопия', 'Qch': 'Qch: классическая голова того же размера + гомотопия',
             # исправленная гомотопия: лучшее по невязке из гомотопии и LM; добавлено после финала, выбрано на разработке
             'M0hs': "M0h′: M0h, исправленная (лучшее по невязке из M0 и M0h; после финала)",
             'M4s': "M4′: M4, исправленная (лучшее по невязке из M2 и M4; после финала)",
             'Qhs': "Qh′: Qh, исправленная (лучшее по невязке из Q и Qh; после финала)",
             'Qchs': "Qch′: Qch, исправленная (лучшее по невязке из Qc и Qch; после финала)"}
SPLIT_RU = {'synth_test': 'синтетика, test (финал)', 'em_hold': 'ЭД, отложенные 1000 (финал)', 'em_final5k': 'ЭД, все 5000 вне разработки (финал)',
            'synth_dev': 'синтетика, разработка', 'em_dev': 'ЭД, разработка'}
COLS = [('method', 'Метод'), ('split', 'Выборка'), ('n_ok', 'Успешно'), ('n_total', 'Всего'),
        ('R2', 'R² (1 = идеально)'), ('R2_ci_low', 'R² ДИ95 низ'), ('R2_ci_high', 'R² ДИ95 верх'),
        ('mae_mag', 'Ошибка |S| (меньше = лучше)'),
        ('median_mae_diagonal', 'Ошибка расстроек, медиана'), ('median_mae_near', 'Ошибка соседних связей, медиана'),
        ('median_mae_cross', 'Ошибка перекрёстных связей, медиана'), ('median_mae_ports', 'Ошибка связей с портами, медиана'),
        ('median_Q_mape_pct', 'Ошибка Q, %, медиана'),
        ('mae_diagonal', 'Ошибка расстроек, среднее'), ('mae_near', 'Ошибка соседних связей, среднее'),
        ('mae_cross', 'Ошибка перекрёстных связей, среднее'), ('mae_ports', 'Ошибка связей с портами, среднее'),
        ('Q_mape_pct', 'Ошибка Q, %, среднее'),
        ('converged_share', 'Доля сошедшихся'), ('time_per_example_s', 'Время на фильтр, с')]


def main(out):
    os.makedirs(out, exist_ok=True)
    rows = [json.load(open(p)) for p in glob.glob(f'{RES}/summary_*.json')]
    df = pd.DataFrame(rows)
    df['_m'] = df['method'].map(ORDER_M.index); df['_s'] = df['split'].map(ORDER_S.index)
    df = df.sort_values(['_s', '_m'])
    tab = pd.DataFrame({ru: df[k] if k in df else None for k, ru in COLS})
    tab['Метод'] = tab['Метод'].map(METHOD_RU); tab['Выборка'] = tab['Выборка'].map(SPLIT_RU)
    tab.round(6).to_csv(f'{out}/summary.csv', index=False, encoding='utf-8-sig')
    if os.path.exists(f'{RES}/q_learning_curve.csv'):
        shutil.copy(f'{RES}/q_learning_curve.csv', f'{out}/q_comparison.csv')
    os.makedirs(f'{out}/details', exist_ok=True)
    per = pd.concat([pd.read_csv(p) for p in glob.glob(f'{RES}/per_example_*.csv')], ignore_index=True)
    per.to_csv(f'{out}/details/per_example.csv', index=False, encoding='utf-8-sig')
    if os.path.isdir(f'{RES}/plots'):
        shutil.copytree(f'{RES}/plots', f'{out}/plots', dirs_exist_ok=True)
    import make_charts
    make_charts.main(f'{out}/plots')
    code = f'{out}/code'
    os.makedirs(code, exist_ok=True)
    for p in glob.glob(f'{HERE}/*.py'):
        shutil.copy(p, code)
    shutil.copy(os.path.join(HERE, '..', 'kaggle', 'build_train_kernel.py'), code)
    for p in glob.glob(f'{WEIGHTS}/*.json') + glob.glob(f'{WEIGHTS}/*.csv'):
        shutil.copy(p, code)
    print('package ->', out, '| summary rows', len(tab), '| per-example rows', len(per))


if __name__ == '__main__':
    main(sys.argv[1])
