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

### Загруженные байты и самостоятельная DE

`run` не разбирает байты самостоятельно. Следующий пример показывает полный путь
от загруженных байтов к массивам и вычислению без весов. `lower` и `upper` —
согласованные границы 29 независимых элементов M в порядке `POSITIONS`, затем
log(Q); их необходимо получить для конкретной задачи, а не угадывать по примеру.
Параметры оптимизатора и паспорт также выбираются для задачи.

```python
import hashlib
import tempfile
from pathlib import Path
from docs.case02_reference import read_s2p
from modules.extract_mq.module import load_passport, run

# uploaded_bytes: bytes; lower и upper: массивы длины 30 с lower < upper.
input_sha256 = hashlib.sha256(uploaded_bytes).hexdigest()  # сохранить в ядре
with tempfile.TemporaryDirectory() as directory:
    path = Path(directory) / 'input.s2p'
    path.write_bytes(uploaded_bytes)
    f_hz, s = read_s2p(path)
response = run(
    inputs={'s_params': {'f_hz': f_hz, 's': s},
            'topology_id': 'case02_12', 'source': 'cst'},
    config={'method': 'de', 'bounds': (lower, upper),
            'method_options': {'de': {'seed': 42}}},
    passport=load_passport(),
)
```

Свойства исходного файла, включая единицы Hz/GHz, обрабатывает `read_s2p`;
полученные `f_hz` всегда в Гц. Вызов с уже разобранными массивами приведён выше.

До вызова ядро проверяет статус модели и паспорт и сохраняет файл. Плагин дополнительно
проверяет указанные topology_id, source и полное попадание частотной сетки в `band_hz`.
Отсутствие topology_id/source останавливает расчёт как `applicability_unknown`,
несовместимость — как `incompatible_model`. По одним S-параметрам топологию подтвердить
нельзя: её передаёт ядро из объекта. Проверка пересечения сетки с полосой объекта,
точного соответствия частотной сетки и выбор модели по паспорту — ответственность ядра;
для CNN собственная проверка покрытия обучающей сетки остаётся в Extractor.

## Ответ

Полные ответы, полученные вызовом `run` и проверенные по схеме 1.0:

- [Успех с неизвестным доверием](examples/extract_mq/success_unknown.json):
  синтетический пример, `de_nominal`, без checkpoint. Он демонстрирует формат,
  а не точность модели; диапазоны и пороги не откалиброваны.
- [Ошибка некорректного входа](examples/extract_mq/error.json).
- [Неизвестная применимость](examples/extract_mq/applicability_unknown.json):
  отсутствуют сведения о топологии и источнике.
- [Несовместимая модель](examples/extract_mq/incompatible_model.json):
  топология не соответствует паспорту.

Проверить примеры (нужен пакет `jsonschema`):

```bash
python -c 'import json, pathlib; from jsonschema import Draft202012Validator; v = Draft202012Validator(json.loads(pathlib.Path("docs/extract_mq_response.schema.json").read_text())); [v.validate(json.loads(p.read_text())) for p in pathlib.Path("docs/examples/extract_mq").glob("*.json")]'
```

Частоты задаются в Гц; S безразмерны, а Q — положительное безразмерное число.
Для S используется порядок `[частота][выходной порт][входной порт]`;
`S21 = s[:, 1, 0]`. Метрики RMSE и MAE считают S11/S21/S22 в линейном масштабе.
`metrics.time_ms` — время последнего вызова метода и прямого расчёта внутри
`InferenceService`, включая проверку результатов; оно не включает чтение файла,
проверки паспорта плагином и хеширование перед запуском. При автоматическом
уточнении оно не включает первоначальный вызов CNN и не является полным временем
запроса. Для измерения полного времени засеките вызов `run` снаружи.

Плагин принимает массивы и вызывает `infer_arrays` без хеша исходного файла,
поэтому `provenance.input_sha256` равен null даже при предварительном чтении байтов.
SHA-256 исходных байтов хранит ядро. `model_sha256` — хеш checkpoint для методов
с CNN, иначе null; `bounds_sha256` — хеш сериализованных границ для методов,
которые их используют. При ошибке до расчёта `provenance` может быть null.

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
