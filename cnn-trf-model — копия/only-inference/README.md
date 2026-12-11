# Инструкция по запуску инференса

## Состав файлов
- `run_folder.py` — пакетный запуск инференса по всем `.s2p`-файлам из указанной папки с сохранением `.npz`
- `inference.py` — загрузка модели и чекпоинта, подготовка входа, уточнение параметров методом TRF (`scipy.optimize.least_squares`)
- `model.py` — архитектура `FilterCNN`, `decode_parameters` и `forward_s_torch`
- `case02_reference.py` — чтение `.s2p` (`read_s2p`), проверка параметров (`validate_parameters`), прямой расчёт `forward_s` и метрики
- `weights/model.pth` — веса обученной сети и статистики нормализации (`y_mean`, `y_std`)

## Подготовка окружения
Установите зависимости:

```bash
python -m pip install numpy scipy scikit-rf torch
```

## Запуск по папке

```bash
python run_folder.py /путь/к/папке_s2p /путь/к/папке_npz
```

Опциональные параметры:
- `--max-nfev` — максимальное число вычислений функции в оптимизаторе TRF (по умолчанию `100`)
- `--prior-weight` — вес априорного слагаемого в уточнении (по умолчанию `1e-4`)

Пример с явными параметрами:

```bash
python run_folder.py /путь/к/папке_s2p /путь/к/папке_npz --max-nfev 100 --prior-weight 1e-4
```