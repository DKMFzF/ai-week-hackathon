# case02-frontend

Интерфейс платформы СВЧ (кейс 02): карточка фильтра, загрузка S2P, результат извлечения
M и Q, проверки и история версий. Сейчас в UI есть каркас и живая проверка связи с API.

## Запуск

```bash
cd apps/service/frontend
npm install
cp .env.example .env.local   # опционально, значение по умолчанию совпадает
npm run dev
```

Приложение: <http://localhost:3000>. Бэкенд ожидается на <http://localhost:8000>
(`CASE02_CORS_ORIGINS` в бэкенде разрешает этот источник).

## Переменные окружения

| Переменная | По умолчанию | Назначение |
| --- | --- | --- |
| `NEXT_PUBLIC_API_BASE_URL` | `http://localhost:8000` | Базовый URL FastAPI |

## Проверки

```bash
npm run lint
npm run typecheck
npm run build
```

## Структура

```
src/
  app/            маршруты App Router, layout и стили
  components/     клиентские компоненты (BackendStatus)
  lib/api.ts      клиент API и разбор контракта ошибок
  lib/types.ts    типы ответов бэкенда
```

Клиент API повторяет контракт бэкенда: успешный ответ — JSON, ошибка — `{ "error": { "code",
"message", "details" } }`. Новые экраны добавляются в `src/app`, сетевые вызовы — в
`src/lib/api.ts`, чтобы типы и обработка ошибок оставались в одном месте.
