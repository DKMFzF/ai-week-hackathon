# Контракт плагина extract_mq 1.0

Точка входа: `modules.extract_mq.module.run(inputs, config, passport) -> dict`.
Результат — JSON-совместимый словарь по [JSON Schema](extract_mq_response.schema.json).
Это интерфейс Python в одном процессе, а не HTTP API. Ядро отвечает за загрузку и
хранение файла, ID запуска/версии/модели, выбор принятой модели, запись результата,
четырёх проверок и решения инженера. Черновой паспорт не делает модель принятой.

## Вход

```python
from docs.case02_reference import read_s2p
from modules.extract_mq.module import load_passport, run

f_hz, s = read_s2p('input.s2p')  # Hz; s — complex ndarray (F, 2, 2)
result = run(
    inputs={'s_params': {'f_hz': f_hz, 's': s},
            'topology_id': 'case02_12', 'source': 'cst'},
    config={'method': 'cnn', 'checkpoint': 'artifacts/case02/cnn.pt'},
    passport=load_passport(),
)
```

Вместо комплексного массива можно передать `s: {"real": ..., "imag": ...}`.
Поддерживаются методы `cnn`, `trf`, `cnn_trf`, `de`, `de_nominal`, `de_trf`, `de_trf_nominal`, `cnn_local`;
четыре метода DE работают без CNN и весов; оптимизационным методам требуется `config.bounds` — пара массивов для 29 элементов
M и log(Q); дополнительные параметры — в `config.method_options`. Формат выхода
от метода не зависит. `cnn_trf` предоставляет уточнение после CNN при явном выборе;
если CNN нарушил заданные диапазоны и переданы bounds, автоматически запускается
один `cnn_trf`; исходная проверка и результат уточнения сохраняются в diagnostics.
При ошибке уточнения сохраняется исходный результат и причина ошибки.
Методы извлечения не получают эталонные метки из комментариев S2P.

Дополнительно доступны исследовательские методы `jax_m0` (LM с номинала),
`jax_m1` (CNN), `jax_m2` (CNN и LM), `jax_m2a` (CNN и Adam), `jax_m3`
(ансамбль), `jax_m4`/`jax_m0h` (гомотопия) и варианты `jax_m4s`/`jax_m0hs`
(выбор меньшей невязки из LM и гомотопии). Квантовые головы и их классические
контроли: `jax_q`, `jax_qc`, `jax_qh`, `jax_qch`, `jax_qhs`, `jax_qchs`.
`jax_qfilter` выполняет эксперимент с квантовой моделью фильтра в симуляторе.
Для CNN передайте путь
к JAX-весам `.npz` в `checkpoint`; они не совместимы с PyTorch checkpoint.
Для M3 рядом должны находиться `cnn_seed1.npz`, `cnn_seed2.npz`, `sigma_z.json`
и `sigma_s.json`; для квантовых голов — `q_heads.npz`. Источник `synthetic` или
`cst` выбирает откалиброванный на соответствующих dev-данных априор M3.
Методы используют фиксированные параметры кейса и диапазон оптимизации
из исследования, а не утверждённые инженерные допуски. Метки входного файла
не используются. Пакеты JAX и Flax устанавливаются отдельно.

До вызова ядро проверяет статус модели и паспорт и сохраняет файл. Плагин дополнительно
проверяет указанные topology_id, source и полное попадание частотной сетки в `band_hz`.
Отсутствие topology_id/source останавливает расчёт как `applicability_unknown`,
несовместимость — как `incompatible_model`. По одним S-параметрам топологию подтвердить
нельзя: её передаёт ядро из объекта. Проверка пересечения сетки с полосой объекта,
точного соответствия частотной сетки и выбор модели по паспорту — ответственность ядра;
для CNN собственная проверка покрытия обучающей сетки остаётся в Extractor.

## Ответ

```json
{
  "schema_version": "1.0",
  "status": "ok",
  "method": {"name": "cnn", "version": "sha256:..."},
  "coupling_matrix": {"M": "массив 14 × 14", "Q": 6500.0},
  "s_params": {
    "f_hz": "массив частот в Гц, длина F",
    "observed": {"real": "массив F × 2 × 2", "imag": "массив F × 2 × 2"},
    "reconstructed": {"real": "массив F × 2 × 2", "imag": "массив F × 2 × 2"}
  },
  "checks": [
    {"kind": "conditions", "status": "pass", "value": null, "threshold": null, "passed": true, "details": {"reason": "..."}},
    {"kind": "ranges", "status": "unknown", "value": null, "threshold": null, "passed": null, "details": {"reason": "..."}},
    {"kind": "reconstruction", "status": "unknown", "value": 0.004, "threshold": null, "passed": null, "details": {"reason": "..."}},
    {"kind": "stability", "status": "unknown", "value": null, "threshold": null, "passed": null, "details": {"reason": "..."}}
  ],
  "trust": {"status": "unknown", "reason": "Не все проверки выполнены или откалиброваны"},
  "metrics": {"complex_rmse": 0.004, "mag_mae": 0.003, "time_ms": 410.0},
  "provenance": {"input_sha256": null, "model_sha256": "...", "bounds_sha256": null},
  "diagnostics": {"duration_seconds": 0.41, "method": {}, "options": {}},
  "error": null
}
```

Это сокращённая иллюстрация форм: строки вместо массивов и числа являются
пояснениями, не валидным примером данных. Для S используется порядок индексов
`[частота][выходной порт][входной порт]`; `S21 = s[:, 1, 0]`. Метрики RMSE и
MAE считают S11/S21/S22 в линейном масштабе. Время — инференс и прямой расчёт,
не время полного запроса. Для уже разобранных массивов `input_sha256` равен null:
хеш оригинального файла должно хранить ядро.

`passed` равен null для `unknown`, в том числе когда проверка не выполнялась.
`red`: не пройдены conditions или reconstruction; `yellow`: первые две критические
проверки пройдены, но не пройдены ranges или stability; `green`: все четыре пройдены;
`unknown`: недостаточно данных для достоверного цвета. При ошибке `status=error`,
`coupling_matrix` и `s_params` равны null, `error` содержит `code` и `message`,
последующие проверки остаются unknown. `method` может быть null, если до вызова
метода дело не дошло.

Паспорт содержит черновые сведения из материалов кейса, а не калибровку.
Проверка ranges выполняется только по явно заданным `param_ranges`: словарь ключей
`M1_1` и т. д. для всех 29 независимых элементов и `Q`, значения `[min, max]`.
Неполный набор не даёт `pass`. Для reconstruction опциональный порог
`thresholds.reconstruction_complex_rmse` относится именно к комплексному RMSE.
Проверка stability пока не выполняется: согласованных шума и порогов нет. Ни примерные
значения из ТЗ, ни диапазоны генерации статьи не используются как калибровка.
