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

## Проверки

```bash
cd apps/service/backend
uv run pytest
uv run ruff check .
```

## Структура

```
app/
  main.py          создание FastAPI-приложения, CORS и обработчики ошибок
  api/router.py    сборка версий API под /api/v1
  api/routes/      маршруты (сейчас health)
  core/config.py   настройки через pydantic-settings
  core/errors.py   единый формат ошибок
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
