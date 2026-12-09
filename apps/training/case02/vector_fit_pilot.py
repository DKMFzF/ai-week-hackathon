"""Пилот рациональной аппроксимации S-параметров без извлечения M/Q."""

import argparse
import json
from pathlib import Path
import time
import warnings

import numpy as np
import skrf as rf
from skrf.vectorFitting import VectorFitting


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('file', type=Path)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--real-poles', type=int, default=0)
    parser.add_argument('--complex-poles', type=int, default=12)
    args = parser.parse_args()
    if args.real_poles < 0 or args.complex_poles < 0 or args.real_poles + args.complex_poles < 1:
        parser.error('Нужно задать хотя бы один полюс')
    network = rf.Network(str(args.file))
    if network.nports != 2 or not np.isfinite(network.s).all():
        raise ValueError('Ожидается двухпортовый файл с конечными S-параметрами')
    fit = VectorFitting(network)
    start = time.perf_counter()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fit.vector_fit(n_poles_real=args.real_poles, n_poles_cmplx=args.complex_poles,
                       parameter_type='s', fit_constant=True, fit_proportional=False)
    predicted = np.column_stack([fit.get_model_response(i, j, network.f)
                                 for i, j in ((0, 0), (1, 0), (1, 1))])
    observed = network.s[:, [0, 1, 1], [0, 0, 1]]
    if not np.isfinite(predicted).all():
        raise ValueError('Рациональная аппроксимация содержит NaN или Inf')
    result = {'file': str(args.file), 'real_poles': args.real_poles,
              'complex_pole_pairs': args.complex_poles, 'seconds': time.perf_counter() - start,
              'complex_rmse': float(np.sqrt(np.mean(np.abs(predicted - observed) ** 2))),
              'magnitude_mae': float(np.mean(np.abs(np.abs(predicted) - np.abs(observed)))),
              'warnings': [str(item.message) for item in caught],
              'note': ('Аппроксимация S на исходных частотах, не извлечение M/Q; '
                       'сходимость, пассивность и заданная топология отдельно не подтверждены.')}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
