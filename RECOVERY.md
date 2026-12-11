# Восстановление проекта из архивной ветки

В этой ветке сохранены исходный код платформы, исследовательские материалы и
локальные веса моделей: JAX — `case02_ml/weights/`, PyTorch и ONNX —
`artifacts/case02/`. Каталоги `deliverable/`, `cnn-trf-model — копия/` и
`llm-agent-test/` содержат дополнительные материалы и эксперименты.

Исходные датасеты из `data/`, локальная база и загруженные файлы платформы из
`apps/service/backend/storage/`, виртуальные окружения, зависимости `node_modules`
и секреты в `.env` не включены. Заполнить ключи для LLM и облачных сервисов нужно
заново. Не удаляйте локальную копию, если понадобятся эти данные или ключи.

## Локальный запуск

Из корня репозитория:

```bash
cd apps/service/backend
uv sync --group dev --group ml
```

Создайте `apps/service/backend/.env.local` с путями относительно этой директории:

```dotenv
CASE02_STORAGE_BACKEND=local
CASE02_ML_CHECKPOINT=../../../artifacts/case02/cnn-compact.pt
CASE02_ML_JAX_CHECKPOINT=../../../case02_ml/weights/cnn_seed0.npz
```

Для LLM дополнительно задайте `CASE02_LLM_API_KEY`, `CASE02_LLM_MODEL` и,
если требуется, `CASE02_LLM_FOLDER_ID`; действующие значения в Git не хранятся.
Файл `artifacts/case02/parameter-ranges.json` содержит исследовательские данные
и не является готовым файлом `CASE02_ML_BOUNDS_FILE` формата двух массивов.

Запустите backend из `apps/service/backend`:

```bash
uv run uvicorn app.main:app --host 127.0.0.1 --port 8000
```

В другом терминале из корня проекта:

```bash
cd apps/service/frontend
npm ci
NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000 npm run dev -- --hostname 127.0.0.1 --port 3000
```

Приложение доступно на `http://127.0.0.1:3000`. Выбор метода показывает, каких
зависимостей или файлов весов не хватает. ML-паспорт и критерии проверок остаются
предварительными; нужны отдельные инженерная калибровка и данные для проверки.
