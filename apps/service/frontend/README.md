# case02-frontend

Интерфейс платформы СВЧ (кейс 02): карточка фильтра, загрузка S2P, результат извлечения
M и Q, проверки и история версий. Сейчас в UI есть каркас, живая проверка связи с API и
статус подключений к Valkey и YDB.

## Стек

- Next.js 16 (App Router, TypeScript) со статическим экспортом (`output: "export"`);
- [Gravity UI](https://gravity-ui.com): `@gravity-ui/uikit` 8 и `@gravity-ui/icons`;
- Tailwind CSS 4 для служебных стилей оболочки.

## Запуск

```bash
cd apps/service/frontend
npm install
cp .env.example .env.local   # опционально, значение по умолчанию совпадает
npm run dev
```

Приложение: <http://localhost:3000>. Бэкенд ожидается на <http://localhost:8000>
(`CASE02_CORS_ORIGINS` в бэкенде разрешает этот источник).

## Статическая сборка

```bash
npm run build     # next build → каталог out/
npm run preview   # раздать out/ на порту 3000 (serve)
```

`out/` — обычная статика: её можно выложить в Object Storage, nginx или любой другой
статический хостинг. `NEXT_PUBLIC_API_BASE_URL` вшивается в бандл на этапе сборки,
поэтому для другого адреса API приложение нужно пересобрать. `cacheComponents` и
`partialPrefetching` отключены: Next.js не поддерживает их вместе с `output: "export"`.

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
  app/            маршруты App Router, layout, провайдер Gravity UI и стили
  components/     клиентские компоненты: статус API и хранилищ
  lib/api.ts      клиент API и разбор контракта ошибок
  lib/types.ts    типы ответов бэкенда
```

Клиент API повторяет контракт бэкенда: успешный ответ — JSON, ошибка — `{ "error": { "code",
"message", "details" } }`. Новые экраны добавляются в `src/app`, сетевые вызовы — в
`src/lib/api.ts`, чтобы типы и обработка ошибок оставались в одном месте.

Gravity UI требует `Provider` (см. `src/app/providers.tsx`) и подключения
`@gravity-ui/uikit/styles/fonts.css` + `styles.css` в layout. Компоненты uikit клиентские,
поэтому страницы с ними помечаются `"use client"`.
