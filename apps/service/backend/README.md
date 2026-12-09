# case02-api

HTTP API платформы СВЧ для кейса 02 (извлечение эквивалентных параметров фильтра).
Бэкенд не содержит ML-кода: модель и расчёты подключаются отдельно из `apps/training` и
`apps/service`, API отвечает за контракты, хранение и сценарий инженера.

## Запуск

```bash
cd apps/service/backend
uv sync
cp .env.example .env
uv run uvicorn app.main:app --reload --port 8000
```

- Swagger: <http://localhost:8000/docs>
- Проверка доступности: `GET /api/v1/health`

Настройки читаются из окружения с префиксом `CASE02_` (см. `.env.example`). Источники CORS
перечисляются через запятую: `CASE02_CORS_ORIGINS=http://localhost:3000,http://127.0.0.1:3000`.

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
| `CASE02_YDB_TOKEN` | IAM-токен для YDB (живёт около 12 часов) |

`task token` перевыпускает IAM-токен, кладёт его в `~/my_token` и обновляет
`apps/service/backend/.env`. Если `CASE02_YDB_TOKEN` пуст, используется
`ydb.credentials_from_env_variables()` — ключ сервисного аккаунта или метаданные ВМ.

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
  api/routes/      маршруты (health и health/dependencies)
  clients/         подключения к Valkey и YDB
  core/config.py   настройки через pydantic-settings
  core/errors.py   единый формат ошибок
  db/schema.py     схема данных YDB: таблицы, ключи и индексы (DDL)
  db/models.py     Pydantic-модели строк YDB
  db/mock_data.py  мок-данные для наполнения таблиц
  db/init_tables.py создание таблиц в YDB (task db-init)
  db/seed.py       наполнение таблиц мок-данными (task db-seed)
  schemas/         Pydantic-схемы ответов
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
