# AI WEEK

- [Документация кейса](https://disk.yandex.ru/d/eyJMPYVlx9Q1mw/%D0%9A%D0%B5%D0%B9%D1%81%D1%8B/%D0%9D%D0%B0%D1%83%D0%BA%D0%B0)

## Локальное окружение для ML

Нужны Python 3.12 и [uv](https://docs.astral.sh/uv/). Из корня репозитория:

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate
uv pip install -r requirements.in
```

Зависимости перечислены в `requirements.in`. После успешной установки их можно зафиксировать командой `uv pip compile requirements.in -o requirements.txt --python .venv/bin/python`; затем для воспроизводимой установки использовать `uv pip install -r requirements.txt`.

Для ноутбуков запустите `jupyter lab` из активированного окружения. Код обучения размещается в `apps/training`, код сервиса — в `apps/service`. Локальные данные (`data/`), окружение (`.venv/`) и результаты (`artifacts/`, `runs/`, `checkpoints/`) не попадают в Git.

## Данные кейса 2

Основной синтетический набор находится в `data/ds_synth_12order/bp12_assembly_synth_dataset_1000k_s2p/`. В нём есть `dataset_info.json`, манифесты и каталоги `train`, `val`, `test`: соответственно 800 000, 200 000 и 1 000 примеров. Каждый `.s2p` содержит 256 частотных точек; частота задана в Гц, S-параметры — в формате действительной и мнимой частей. Целевые параметры записаны в комментарии заголовка файла; их нельзя использовать как вход сети.

В `data/ds_filter_12order/` находятся электродинамические данные и архивы. Исходные архивы и уже распакованные файлы повторно распаковывать не требуется. Метаданные набора описывают фиксированные фазовые параметры и затухание портов: перед обучением нужно согласовать их обработку с `docs/case02_reference.py`.

План экспериментов и ограничения оценки описаны в [исследовании методов](research/dima/методы-извлечения-параметров.md). В частности, параметры нормируются по train, а отложенный test используется только для итоговой оценки.

## Первая модель кейса 2

Базовая CNN обучается на комплексных S11, S21 и S22 и предсказывает 29 элементов матрицы M и log(Q). Частотная сетка и нормализация целевых параметров сохраняются вместе с лучшими по validation весами. Для первого эксперимента по умолчанию используются первые 10 000 примеров train и 1 000 val; это ограничение для быстрой итерации, а не утверждение о достаточном качестве.

```bash
python -m apps.training.case02.train --epochs 10 --train-limit 10000 --val-limit 1000
```

Результат сохраняется в `artifacts/case02/cnn.pt`. Использование из Python:

```python
from apps.service.case02 import Extractor

extractor = Extractor('artifacts/case02/cnn.pt')
result = extractor.extract_file('path/to/filter.s2p')
print(result['M'], result['Q'], result['complex_rmse'])
```

Также доступен `extract(frequencies_hz, s)`: частоты в Гц, комплексный S формы `(F, 2, 2)`; восстановленный S возвращается на исходной сетке. Частотный диапазон должен покрывать сетку обучения. Невязка отклика — диагностика, а не оценка точности M и Q или откалиброванный уровень доверия. Пока модель не обучена и не оценена на отложенных данных, её результаты нельзя считать проверенными. Оценивать синтетику и электродинамические данные нужно раздельно; меток M и Q для EM нет.

## Диагностика одного файла

```bash
python -m apps.service.analysis path/to/filter.s2p --topology case02_12 --output artifacts/case02/analysis.json
```

JSON содержит исходные и восстановленные комплексные S-параметры на исходной сетке, M, Q и четыре проверки: заявленная топология, диапазон частот, комплексный RMSE отклика и устойчивость M и Q при возмущении входа. Для устойчивости M сравнивается с согласованием знаков. Уровень шума и seed доступны через Python-функцию `analyze`.

Пороги ошибок пока не откалиброваны: без них статус соответствующих проверок и общее доверие будут `unknown`. После согласования пороги можно передать как `--response-limit`, `--stability-limit` (максимальная групповая MAE M) и `--q-stability-limit` (относительное изменение Q). Зелёный статус означает только прохождение заданных проверок и не гарантирует точность извлечённых M и Q. Неподдерживаемая топология и неподходящий частотный диапазон отклоняются.

Для отдельной оценки электродинамического набора без меток M и Q:

```bash
python -m apps.training.case02.evaluate_em path/to/em-directory --output artifacts/case02/em-evaluation.json
```

Команда обрабатывает файлы в алфавитном порядке, опциональный `--limit` ограничивает их число. Отчёт содержит метрики отклика по успешно обработанным файлам и список ошибок. Выборки для разработки и итоговой оценки нужно разделить заранее.

Разбиение фиксируется по относительному пути и seed, поэтому повторный запуск с тем же набором файлов создаёт те же списки:

```bash
python -m apps.training.case02.split_em data/ds_filter_12order
python -m apps.training.case02.evaluate_em data/ds_filter_12order --manifest artifacts/case02/em-splits/dev.json --output artifacts/case02/em-dev.json
```

В `artifacts/case02/em-splits/` создаются `dev.json` и `holdout.json`. Отложенную выборку используют после выбора модели и фиксации настроек. При добавлении файлов существующие назначения не меняются, но состав выборок и отчёт нужно зафиксировать заново.

## Платформа: API и интерфейс

Сервис платформы разделён на два приложения:

- `apps/service/backend` — FastAPI (Python 3.12, [uv](https://docs.astral.sh/uv/)) с
  подключениями к Yandex Managed Service for Valkey и YDB;
- `apps/service/frontend` — Next.js (App Router, TypeScript, Gravity UI) со статическим
  экспортом.

Требования: Python 3.12, uv, Node.js 20.9+ и npm. Установка и запуск из корня:

```bash
task install     # uv sync + npm install
task dev         # FastAPI на :8000 и Next.js на :3000
```

Без Task доступны прямые команды:

```bash
cd apps/service/backend && uv run uvicorn app.main:app --reload --port 8000
cd apps/service/frontend && npm run dev
```

Swagger — <http://localhost:8000/docs>, интерфейс — <http://localhost:3000>. Проверки:
`task test` (pytest), `task lint` (ruff + eslint + tsc). Настройки бэкенда читаются из
окружения с префиксом `CASE02_` (см. `apps/service/backend/.env.example`), фронтенд
использует `NEXT_PUBLIC_API_BASE_URL`. Контракт ошибок и структура приложений описаны в
README каждого приложения.

`task build` собирает статический фронтенд в `apps/service/frontend/out`, `task preview`
раздаёт его на :3000, `task check-deps` проверяет подключения к Valkey и YDB через
`/api/v1/health/dependencies`. IAM-токен для YDB живёт около 12 часов, его перевыпускает
`task token` (обновляет `~/my_token` и `.env` бэкенда).

`task valkey` поднимает локальный Valkey в Docker на случай работы без облака
(`task valkey-down` останавливает контейнер, адрес переопределяется в
`apps/service/backend/.env.local`). Облачный кластер `valkey-tls` создан с TLS и публичным
IP и доступен с рабочей машины на порту 6380 с корневым сертификатом из
`apps/service/backend/certs/`.

## Полезные ссылки

- [Просмотр S-параметров](https://tersaeda.com/ru/tools/touchstone-viewer)
