# case02-api

HTTP API платформы СВЧ для кейса 02 (извлечение эквивалентных параметров фильтра).
API отвечает за объекты, версии, проверку .s2p и извлечение M и Q.
Доступны статичный расчёт, подключаемые методы ML и агент рекомендаций. Обучение
из API не запускается: принятый запрос на дообучение сохраняется как черновик.

В текущем репозитории отсутствует реализация `app.storage` для YDB/S3,
поэтому доступно только файловое хранилище `CASE02_STORAGE_BACKEND=local`.
Для облачного режима нужны отсутствующие исходные файлы; настройка учётных
данных сама по себе его не включает.

## Запуск

```bash
cd apps/service/backend
uv sync
cp .env.example .env
uv run uvicorn app.main:app --reload --port 8000
```

- Swagger: <http://localhost:8000/docs>
- Проверка доступности: `GET /api/v1/health`

## Методы ML

Для ML-методов дополнительно выполните `uv sync --group dev --group ml` (или `task install-ml`
из корня репозитория). Каталог
`GET /api/v1/ml/methods` сообщает доступность каждого метода и причину его отсутствия.
Выбранный идентификатор передаётся в multipart-поле `method` при создании версии;
без него используется прежний статический расчёт.

Пути весов на сервере задаются в `CASE02_ML_CHECKPOINT` для PyTorch и
`CASE02_ML_JAX_CHECKPOINT` для JAX. Для методов с ограничениями задайте
`CASE02_ML_BOUNDS_FILE`: JSON из двух массивов по 30 чисел (29 элементов M и log(Q),
нижние и верхние границы). Эти исследовательские артефакты и границы не означают,
что модель принята или проверена на всех изделиях. Пути и границы клиент не передаёт.
ML-паспорт требует f0 12,73 ГГц, полосу 41 МГц, 12 резонаторов, 11 соседних и четыре
перекрёстные связи (2,11), (3,10), (4,9), (5,8), а также источник synthetic или cst.
Для MVP в черновой паспорт внесены экспериментальные диапазоны синтетического
обучения и предварительные пороги: комплексный RMSE 0,03, изменение M 0,02 и Q 5%
на двух повторах с шумом 10⁻⁴. Это не утверждённые допуски: требуется калибровка
на независимых synthetic и CST данных. Повторные расчёты увеличивают время запуска.
Если повтор не выполнен, устойчивость и доверие могут остаться `unknown`.
При ошибке ML-плагина его структурированный ответ сохраняется в `run.ml_result`;
для успешного запуска он доступен в `analysis.ml_result`. Если расчёт не дошёл
до вызова плагина, `run.ml_result` остаётся `null`.

Настройки читаются из окружения с префиксом `CASE02_` (см. `.env.example`). Источники CORS
перечисляются через запятую: `CASE02_CORS_ORIGINS=http://localhost:3000,http://127.0.0.1:3000`.
Вне production дополнительно разрешаются любые локальные порты (`localhost` и `127.0.0.1`),
поэтому если `next dev` занял порт 3001, запрос создания версии не блокируется CORS.

## Агент рекомендаций

После расчёта интерфейс открывает WebSocket `/api/v1/versions/{id}/agent/ws` и
запрашивает рекомендацию. В событии `agent.state` приходит сохранённое состояние;
после переподключения отправляется текущий снимок. Клиент отправляет `ping`, сервер
отвечает `pong`. `POST /api/v1/versions/{id}/agent/suggest` запускает формирование,
а `GET /api/v1/versions/{id}/agent` позволяет прочитать состояние без WebSocket.

Агент рекомендует сам: когда предыдущий цикл завершён (`status: complete`), нет
ожидающего решения предложения и не исчерпан лимит шагов, WebSocket-соединение
запускает следующий вызов LLM — нажимать «Подобрать метод с ИИ» для первого показа
не нужно. Кнопка остаётся для повторного запроса.

Вызов LLM выполняется в режиме стриминга: поле `generation` состояния содержит
`reasoning` (ход рассуждений модели) и `text` (итоговый ответ модели). Оба поля
дополняются по мере генерации и приходят клиенту в `agent.state`, поэтому текст от
модели виден до решения инженера. При сбое модели в `generation.reason` остаётся
причина резервного правила. Служебные этапы (запрос, проверка серверными
правилами, итоговое предложение) сохраняются в `generation.events` для отладки и
`GET .../agent`, но в интерфейсе список этапов не выводится.

Инженер принимает или отклоняет предложение через
`POST /api/v1/versions/{id}/agent/decide` с JSON
`{"proposal_id":"...","outcome":"accepted"}` или `"rejected"`. После принятого
подбора backend запускает существующий расчётный метод и сохраняет новый запуск с
`parent_run_id`, `expect` и `attempt_key`. Состояние, предложения и решения хранятся
локально; на версию предусмотрено до трёх вызовов агента и до двух подборов.
Инженерный отчёт создаётся после завершающего решения, отчёт заказчика — через
`POST /api/v1/versions/{id}/report`; готовый результат приходит в состоянии агента.
Кнопка «Скачать отчёт» в карточке объекта всегда на месте, но активируется только
после того, как отчёт заказчика подготовлен.

Повторный `suggest` с `intent=improve` не предлагает действие, которое уже было
принято или отклонено. При принятии терминального решения backend сразу проверяет
следующую рекомендацию: если она совпала бы с принятой, сессия получает
`exhausted: true`, и кнопка «Подобрать метод с ИИ» не появляется вовсе. Если дубль
всплывает позже (например, после отклонения), `proposal` очищается, агент готовит
итоговый отчёт и завершает сессию как успешную (`status: complete`), а интерфейс
показывает зелёный статус «Все решения приняты». Повторные запросы не расходуют
лимит шагов.

`CASE02_LLM_API_KEY`, `CASE02_LLM_MODEL`, `CASE02_LLM_FOLDER_ID` и
`CASE02_LLM_BASE_URL` настраивают клиент Yandex Cloud; также поддерживаются имена
`YC_API_KEY`, `YC_MODEL`, `YC_FOLDER_ID`, `YC_BASE_URL` из прототипа. При ошибке
модели работает детерминированное резервное правило с соответствующей пометкой.
Модель выбирает метод из списка допустимых при разрешённом действии; сервер
повторно проверяет ограничения и настройки. Отчёты собираются из переданных фактов.
Методы `jax_m4s`, `jax_m2`, `cnn_trf_upload`, `jax_q` и `jax_qc` предлагаются
при совместимом паспорте, наличии зависимостей и артефактов. Это не доказанные
эквиваленты демонстрационных `nn_refine` и `nn_math`.

`GET /api/v1/agent/demos` и `/api/v1/agent/demos/{1..8}` показывают изолированные
подготовленные сценарии. Они не меняют реальные расчёты и решения. Порогов и
проверок, отсутствующих в ML-паспорте, агент не выдумывает: статус остаётся
`unknown`. Паспорт ML-модуля в репозитории черновой; реестр принятых моделей по
топологиям и промышленное YDB/S3-хранилище ещё не реализованы. При использовании
локальных файлов требуется сохраняемый том и один процесс backend; в нескольких
контейнерах общий журнал и задания необходимо вынести во внешнее хранилище.

## Объекты, версии и статичный расчёт

| Метод и путь | Назначение |
| --- | --- |
| `GET /api/v1/objects` | список объектов с версиями и последним доверием |
| `POST /api/v1/objects` | создать объект: имя, число резонаторов, f0, полосу, канал |
| `GET /api/v1/objects/{id}` | объект, версии, статус |
| `GET /api/v1/objects/{id}/versions` | список версий объекта (от первой к последней) |
| `POST /api/v1/objects/{id}/versions` | multipart: источник, образец, изменение и `.s2p`; сразу выполняет расчёт |
| `GET /api/v1/versions/{id}` | версия, запуск, проверки, график и схема резонаторов |
| `POST /api/v1/versions/{id}/decisions` | записать решение инженера (допуск к сборке) |
| `GET /api/v1/journal` | полная история действий; фильтр `object_id`, `limit` |

Пайплайн версии: файл сохраняется в `storage/s2p/…` → проверка Touchstone (2 порта,
возрастающие частоты в Гц, ≥ 51 точки, пассивность, покрытие полосы объекта) → статичный
расчёт M 14×14 и Q → четыре проверки и уровень доверия → JSON результата в `storage/results/`.

Статичный расчёт (`app/analysis`) подбирает 29 элементов матрицы связи и добротность
методом наименьших квадратов по прямой модели из `docs/case02_reference.py`. Это
детерминированный численный метод, а не ML: одинаковый файл и паспорт дают одинаковый
результат. Модуль поддерживает топологию на 12 резонаторов; для другой топологии версия
создаётся, но запуск завершается с причиной и красным уровнем доверия.

Пороги проверок фиксированы для MVP (`RESPONSE_RMS_LIMIT`, `STABILITY_M_LIMIT`,
`STABILITY_Q_LIMIT` в `app/analysis/static.py`) и ещё не откалиброваны на отложенных данных.

Демонстрационный файл, который проходит проверку и расчёт:

```bash
# из apps/service/backend
uv run python -m scripts.generate_sample_s2p
```

Скрипт пишет `apps/service/frontend/public/samples/ku-12-channel-3.s2p` и копию в
`tests/fixtures/`. Файл построен для объекта «12 резонаторов · f0 12,73 ГГц · полоса 36 МГц».

## Хранилище

Способ хранения выбирается `CASE02_STORAGE_BACKEND`:

| Режим | Объекты, версии, журнал | Файлы `.s2p` и JSON расчёта |
| --- | --- | --- |
| `local` (по умолчанию) | `storage/platform.json` | `storage/s2p/`, `storage/results/` |
| `ydb` | таблицы YDB из `app/db/schema.py` | Yandex Object Storage (S3) |

Локальный режим не требует облака и используется в разработке и тестах:

```
storage/
  platform.json     объекты, версии и запуски (записи только добавляются)
  s2p/<object>/     исходные файлы версий
  results/<run>.json результаты статичного расчёта
```

В режиме `ydb` API читает и пишет строки в таблицы `object`, `version`, `run`,
`decision` и `journal`, а файлы кладёт в бакет (`s2p/<object>/<version>.s2p`,
`results/<run>.json`). Настройки: `CASE02_S3_BUCKET`, `CASE02_S3_ACCESS_KEY`,
`CASE02_S3_SECRET_KEY`, `CASE02_S3_ENDPOINT` (по умолчанию
`https://storage.yandexcloud.net`), `CASE02_S3_REGION` и необязательный
`CASE02_S3_PREFIX`.

`LocalStore` перед каждым чтением и записью сверяет время изменения и размер
`platform.json` и перечитывает индекс, если файл перезаписал другой процесс.
Поэтому несколько локальных экземпляров API (например, на портах 8000 и 8001,
запущенных в разное время) видят объекты и версии друг друга и не отвечают
404 на уже созданные записи.

Схема проверяется при старте: ``ensure_schema`` создаёт недостающие таблицы и
добавляет новые колонки через ``ALTER TABLE`` (данные сохраняются), поэтому
`task db-init` нужен только для явной миграции из консоли.

## Журнал и решения

Каждое изменение состояния записывается в `journal` (только добавление, без
перезаписи): создание объекта, создание версии, отказ загрузки `.s2p`, успешный и
неуспешный расчёт, решение «допустить к сборке». События содержат ссылки на объект,
версию и запуск, поэтому история остаётся читаемой и после появления новых версий.

```bash
curl "http://localhost:8000/api/v1/journal?limit=50"
curl -X POST http://localhost:8000/api/v1/versions/<version_id>/decisions \
  -H 'Content-Type: application/json' \
  -d '{"action": "accept_for_assembly", "compare_with": "<prev_version_id>", "comment": "допускаем"}'
```

## Облачные сервисы

Бэкенд подключается к Yandex Managed Service for Valkey и Yandex Managed Service for YDB.

| Переменная | Назначение |
| --- | --- |
| `CASE02_VALKEY_HOST`, `CASE02_VALKEY_PORT` | Хост и порт Valkey (TLS + публичный доступ → 6380) |
| `CASE02_VALKEY_USERNAME`, `CASE02_VALKEY_PASSWORD` | Пользователь и пароль Valkey |
| `CASE02_VALKEY_DB`, `CASE02_VALKEY_TLS` | Номер базы и режим TLS |
| `CASE02_VALKEY_CA_CERT_FILE` | Путь к корневому сертификату Yandex Cloud |
| `CASE02_VALKEY_SSL_CHECK_HOSTNAME` | Проверять соответствие hostname сертификату (по умолчанию `true`) |
| `CASE02_YDB_ENDPOINT`, `CASE02_YDB_DATABASE` | grpcs-эндпоинт и путь базы YDB |
| `CASE02_YDB_TOKEN` | Статический IAM-токен для YDB (живёт около 12 часов) |
| `CASE02_YDB_TOKEN_COMMAND` | Команда выпуска токена с автообновлением (локально `yc iam create-token`) |
| `YDB_METADATA_CREDENTIALS` | `1` в Serverless Container: токен берётся из метаданных и обновляется автоматически |

Способ аутентификации выбирается по приоритету:

1. `CASE02_YDB_TOKEN` — статический токен. `task token` перевыпускает его, кладёт
   в `~/my_token` и обновляет `apps/service/backend/.env`; нужен, только если
   процесс не может сам выпускать токен.
2. `CASE02_YDB_TOKEN_COMMAND` — локальный режим по умолчанию: бэкенд сам запускает
   `yc iam create-token`, кэширует токен и перевыпускает его до истечения срока
   (`CommandTokenCredentials` в `app/clients/ydb.py`). `task token` не нужен.
3. Оба параметра пусты — `ydb.credentials_from_env_variables()`: в контейнере
   `YDB_METADATA_CREDENTIALS=1` берёт токен из метаданных сервисного аккаунта и
   обновляет его сам, ключ сервисного аккаунта — из `YDB_SERVICE_ACCOUNT_KEY_FILE_CREDENTIALS`.

Состояние подключений отдаёт `GET /api/v1/health/dependencies`:

```json
{
  "status": "degraded",
  "valkey": {"status": "unavailable", "latency_ms": null, "error": "..."},
  "ydb": {"status": "ok", "latency_ms": 91.16, "error": null}
}
```

Возможные значения статуса: `ok`, `unavailable`, `not_configured`. Кластер `valkey-tls`
создан с TLS и публичным IP, поэтому доступен и с рабочей машины, и из облачной сети.
Подключение идёт на порт 6380, корневой сертификат — `certs/YandexInternalRootCA.crt`
(скачан с `https://storage.yandexcloud.net/cloud-certs/RootCA.pem`). YDB serverless
доступен по интернету.

### Локальный Valkey (опционально)

Если облако недоступно (нет сети или квоты), можно поднять Valkey в Docker. Адрес
переопределяется в `apps/service/backend/.env.local`: файл читается после `.env` (поздние
файлы приоритетнее) и не попадает в git.

```dotenv
CASE02_VALKEY_HOST=localhost
CASE02_VALKEY_PORT=6379
CASE02_VALKEY_USERNAME=
CASE02_VALKEY_PASSWORD=
CASE02_VALKEY_TLS=false
CASE02_VALKEY_CA_CERT_FILE=
```

```bash
task valkey        # docker compose up -d valkey
task backend       # API видит локальный Valkey
task valkey-down   # остановить контейнер
```

Чтобы вернуться к облачному кластеру, удалите `.env.local`.

## Деплой в Serverless Containers

На странице «Модели» один файл `.s2p` запускает сравнение M4s, M2, CNN-TRF, Q и Qc
через `POST /api/v1/ml/compare`. Достаточно multipart-поля `file`. Принимаются файлы
кейса в диапазоне 12,627912–12,832914 ГГц, от 51 до 4001 частотных точек.
Веса этого сравнения находятся в `modules/extract_mq/weights/`. Режим `CNN-TRF`
использует отдельный переданный чекпоинт. Для ЭД он подгоняет параметры на 256 точках,
а график и ошибки считаются на исходных частотах файла.

Образ собирается из корня репозитория (linux/amd64, порт 8080) и публикуется в Container
Registry, затем выкладывается новой ревизией контейнера `case02-backend`:

```bash
yc container registry configure-docker   # один раз: доступ к cr.yandex

docker buildx build --platform linux/amd64 \
  -f apps/service/backend/Dockerfile \
  -t cr.yandex/crpo68lbtofbbmbd3oj9/case02-backend:model-comparison --push .

yc serverless container revision deploy \
  --container-id bba4otu7c1er3gbegnot \
  --image cr.yandex/crpo68lbtofbbmbd3oj9/case02-backend:model-comparison \
  --service-account-id ajef7cd8hk1r480m5nvi \
  --memory 2GB --cores 1 --core-fraction 100 \
  --execution-timeout 120s --concurrency 1 \
  --environment CASE02_ENVIRONMENT=production \
  --environment CASE02_STORAGE_BACKEND=ydb \
  --environment CASE02_S3_BUCKET=<bucket> \
  --environment CASE02_S3_ACCESS_KEY=<key-id> \
  --environment CASE02_S3_SECRET_KEY=<secret> \
  --environment CASE02_STORAGE_DIR=/tmp/storage \
  --environment "CASE02_CORS_ORIGINS=<origin сайта S3>,http://localhost:3000" \
  --environment CASE02_YDB_ENDPOINT=grpcs://ydb.serverless.yandexcloud.net:2135 \
  --environment CASE02_YDB_DATABASE=/ru-central1/b1guofe6af1i1q06kfbu/etnv4gua7hcclamidnpa \
  --environment YDB_METADATA_CREDENTIALS=1 \
  # плюс CASE02_VALKEY_* из apps/service/backend/.env
```

После деплоя проверка:

```bash
curl https://bba4otu7c1er3gbegnot.containers.yandexcloud.net/api/v1/health/dependencies
# {"status":"ok","valkey":{"status":"ok",...},"ydb":{"status":"ok",...}}
```

Важно: `YDB_METADATA_CREDENTIALS=1` требует пакета `requests` (он в зависимостях) и
сервисного аккаунта с доступом к YDB — тогда IAM-токен обновляется автоматически и
`CASE02_YDB_TOKEN` в контейнере не нужен.

## Схема данных в YDB

Структуры хранения описаны в `app/db/schema.py` — единый источник правды (таблицы,
колонки, первичные ключи, вторичные индексы). Типизированные строки тех же таблиц —
в `app/db/models.py`. Соответствие моделей и схемы проверяется тестом.

```bash
task db-init
# или напрямую
cd apps/service/backend && uv run python -m app.db.init_tables
```

Создание идемпотентно (`CREATE TABLE IF NOT EXISTS`), повторный запуск безопасен.
Связи «один ко многим» опираются на глобальные вторичные индексы по колонкам-внешним
ключам.

Наполнить таблицы мок-данными (описаны в `app/db/mock_data.py`, пишутся через `UPSERT`):

```bash
task db-seed
# или напрямую
cd apps/service/backend && uv run python -m app.db.seed
```

| Таблица | Назначение | Ключ | Индексы |
| --- | --- | --- | --- |
| `object` | Объект (топология, номиналы, канал) | `id` | — |
| `requirement` | Требование ТЗ | `id` | `object_id` |
| `version` | Версия объекта | `id` | `object_id` |
| `data_type` | Тип данных результата | `code` | — |
| `module` | Модуль (base/addon) | `id` | — |
| `model` | Модель | `id` | `module_id` |
| `dataset` | Обучающий набор | `id` | `model_id` |
| `run` | Запуск | `id` | `version_id`, `model_id` |
| `result` | Результат запуска | `id` | `run_id` |
| `check` | Проверка запуска | `id` | `run_id` |
| `decision` | Решение по версии | `id` | `version_id` |

## Проверки

```bash
cd apps/service/backend
uv run pytest
uv run ruff check .
```

## Структура

```
app/
  main.py          создание FastAPI-приложения, CORS, lifespan и обработчики ошибок
  api/router.py    сборка версий API под /api/v1
  api/routes/      health, objects, versions
  api/views.py     сборка ответов из записей хранилища
  analysis/        разбор .s2p, прямая модель и статичный расчёт M/Q
  clients/         подключения к Valkey и YDB
  core/config.py   настройки через pydantic-settings
  core/errors.py   единый формат ошибок и ServiceError
  db/schema.py     схема данных YDB: таблицы, ключи и индексы (DDL)
  db/models.py     Pydantic-модели строк YDB
  db/mock_data.py  мок-данные для наполнения таблиц
  db/init_tables.py создание таблиц в YDB (task db-init)
  db/seed.py       наполнение таблиц мок-данными (task db-seed)
  schemas/         Pydantic-схемы объектов, версий и расчёта
  storage/         локальное хранилище JSON + файлы (.s2p, результаты)
scripts/           генерация демонстрационного .s2p
tests/             pytest + httpx TestClient
```

## Контракт ошибок

Все ошибки возвращаются в одном виде, чтобы фронтенд мог показать причину:

```json
{
  "error": {
    "code": "validation_error",
    "message": "Некорректные параметры запроса",
    "details": []
  }
}
```

`code` — машиночитаемый идентификатор: `http_404`, `validation_error`, `internal_error`.
`details` присутствует только при наличии дополнительных данных.

## Дальше по бэклогу

`docs/taskfile.yaml` задаёт задачи BE-01…BE-10: схема хранения, версии фильтра, загрузка S2P,
запуски, проверки, решения инженера. API-контракты (ARCH-02) фиксируются до реализации
остальных маршрутов.
