"""Обзорные графики для аналитиков: python make_charts.py OUT_DIR  (читает results/summary_*.json, q_learning_curve.csv)

overview_convergence.png — доля точных решений по методам (синтетика, финал)
overview_em_error.png    — ошибка характеристики на ЭД-данных (финал)
q_learning_curve.png     — квантовая голова против классических по объёму обучения
"""
import sys, os, glob, json
import numpy as np, pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.ticker

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.environ.get('CASE02_RESULTS', os.path.join(HERE, '..', 'results'))
TEXT, TEXT2, GRID, MUTED = '#191919', '#666666', '#e5e5e5', '#b5b5b5'
ACCENT = '#257de0'                                   # слот 1 эталонной палитры: выделенный метод
SERIES = ['#257de0', '#f47230', '#00b894']           # слоты 1–3 (проверены попарно для CVD)
MAIN = 'M4'
SHORT = {'M0': 'M0 без ML', 'M0h': 'M0h математика без ML', 'M1': 'M1 только сеть', 'M2': 'M2 сеть + LM',
         'M2a': 'M2a сеть + Adam (статья)', 'M3': 'M3 ансамбль + априор', 'M4': 'M4 сеть + гомотопия',
         'Q': 'Q квантовая голова + LM', 'Qc': 'Qc классическая голова + LM',
         'Qh': 'Qh квантовая голова + гомотопия', 'Qch': 'Qch классическая голова + гомотопия'}
plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'text.color': TEXT, 'axes.labelcolor': TEXT2,
                     'xtick.color': TEXT2, 'ytick.color': TEXT, 'axes.edgecolor': GRID})


def summaries(split):
    rows = [json.load(open(p)) for p in glob.glob(f'{RES}/summary_*_{split}.json')]
    return pd.DataFrame(rows)


def hbar(df, col, title, xlabel, path, fmt, best_low=False, percent=False):
    df = df.dropna(subset=[col]).sort_values(col, ascending=not best_low)
    if df.empty:
        return
    fig, ax = plt.subplots(figsize=(7.5, 0.45 * len(df) + 1.3))
    colors = [ACCENT if m == MAIN else MUTED for m in df['method']]
    ax.barh([SHORT.get(m, m) for m in df['method']], df[col], height=0.65, color=colors)
    for y, v in enumerate(df[col]):
        ax.text(v, y, ' ' + fmt(v), va='center', color=TEXT, fontsize=9)
    ax.set_title(title, loc='left', fontsize=11, color=TEXT)
    ax.set_xlabel(xlabel)
    ax.grid(axis='x', color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ('top', 'right', 'left'):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis='y', length=0)
    ax.set_xlim(0, df[col].max() * 1.18)
    if percent:
        ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0))
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def q_curve(path):
    p = f'{RES}/q_learning_curve.csv'
    if not os.path.exists(p):
        return
    d = pd.read_csv(p)
    zc = [c for c in d.columns if c.startswith('zmae_')]
    d['err'] = d[zc].mean(1)
    ref = d[d['head'].str.startswith('cnn')]['err']
    d = d[~d['head'].str.startswith('cnn')].copy(); d['train_size'] = d['train_size'].astype(int)
    names = {'quantum': 'квантовая, 8 кубитов (1206 парам.)', 'classic': 'классическая MLP (1227 парам.)', 'linear_only': 'линейная (990 парам.)'}
    fig, ax = plt.subplots(figsize=(7.5, 4))
    for c, (k, lab) in zip(SERIES, names.items()):
        s = d[d['head'] == k].sort_values('train_size')
        ax.plot(s['train_size'], s['err'], color=c, lw=2, marker='o', ms=6, label=lab)
        ax.text(s['train_size'].iloc[-1] * 1.08, s['err'].iloc[-1], lab, color=TEXT, va='center', fontsize=9)
    if len(ref):
        ax.axhline(ref.iloc[0], color=TEXT2, lw=1, ls='--')
        ax.text(d['train_size'].min(), ref.iloc[0], ' полная CNN (M1)', color=TEXT2, va='bottom', fontsize=9)
    ax.set_xscale('log'); ax.set_xlim(right=d['train_size'].max() * 4)
    ax.set_xlabel('объём обучения головы, примеров'); ax.set_ylabel('средняя ошибка параметров, норм. ед.')
    ax.set_title('Уточнитель поверх CNN: квантовый против классических с тем же числом параметров', loc='left', fontsize=11)
    ax.grid(color=GRID, lw=0.8); ax.set_axisbelow(True)
    for s in ('top', 'right'):
        ax.spines[s].set_visible(False)
    ax.legend(frameon=False, fontsize=9, loc='upper right')
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def main(out):
    os.makedirs(out, exist_ok=True)
    pct = lambda v: f'{100 * v:.1f}%'
    hbar(summaries('synth_test'), 'converged_share', 'Доля точных решений (синтетика, 1000 фильтров, финал)',
         'доля фильтров, где найдено точное решение', f'{out}/overview_convergence.png', pct, percent=True)
    hbar(summaries('em_hold'), 'mae_mag', 'Ошибка восстановленной характеристики на ЭД-данных (1000 фильтров, финал)',
         'средняя ошибка |S| (меньше = лучше)', f'{out}/overview_em_error.png', lambda v: f'{v:.4f}', best_low=True)
    q_curve(f'{out}/q_learning_curve.png')


if __name__ == '__main__':
    main(sys.argv[1])
