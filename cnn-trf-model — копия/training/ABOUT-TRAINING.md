# Инструкция по обучению модели `FilterCNN`

## 1. Окружение и воспроизводимость
* **Платформа и железо:** Google Colab, ускоритель GPU (`T4`), Python 3, PyTorch.
* **Дополнительные библиотеки:** `requests`, `tqdm`, `rarfile` (плюс системный `unrar`), `scikit-rf`, а также локальный модуль `case02_reference` (`ref`).
* **Фиксация сидов:** `SEED = 42` задан для `random`, `np.random`, `torch.manual_seed` и `torch.cuda.manual_seed_all`.

---

## 2. Подготовка данных и выборки
1. Архив загружается с Яндекс Диска (`https://disk.yandex.ru/d/8pddJ7lSHredXg`) в `/content/outer_archive`, последовательно распаковывается (`zip` -> `ai_week2/данные.rar` -> `bp12_assembly_synth_dataset_1000k_s2p.zip` размером ~20.59 ГБ) и извлекается в `/content/dataset` (содержит папки `train`, `val`, `test` и манифесты).
2. **Объём использованных данных:**
   * **Обучающая выборка (`train_small`):** первые **100 000** синтетических примеров из `train_dataset`.
   * **Валидационная выборка (`val_small`):** первые **20 000** примеров из `val_dataset` (внутри функции `validate` по умолчанию оценивается до `10 000` сэмплов для общих метрик и до `1 000` сэмплов для метрик параметров).
   * **Тестовая выборка (`test_loader`):** сформирована из `test_dataset` (`shuffle=False`, `drop_last=False`).
3. **Формат входа и таргета (`S2PDataset`):**
   * **Вход `x`:** тензор формы `(8, F)` (`float32`) — действительная и мнимая части параметров `S11`, `S21`, `S12`, `S22` из `.s2p`-файлов; вектор частот `f_hz` возвращается отдельно (`float64`).
   * **Таргет `y`:** вектор из **30** значений (`float32`) — 29 значений матрицы связей `M` (размера `14×14`, 12 резонаторов и 2 порта, в порядке `ref.POSITIONS`) и `np.log(q)` (натуральный логарифм добротности `Q`).
   * **Нормализация таргетов:** статистики `y_mean` и `y_std` (с нижним порогом `1e-6`) вычисляются функцией `compute_target_statistics` по `20 000` сэмплам `train_dataset` и используются для нормировки/обратного масштабирования.

---

## 3. Архитектура модели (`FilterCNN`)
* **Экстрактор признаков (`feature_extractor`):**
  * `Conv1d(8, 32, kernel_size=7)` -> `SiLU` -> `AvgPool1d(3, stride=3)`
  * `Conv1d(32, 64, kernel_size=5)` -> `SiLU`
  * `Conv1d(64, 64, kernel_size=5)` -> `SiLU` -> `MaxPool1d(2, stride=2)`
  * `Conv1d(64, 128, kernel_size=5)` -> `MaxPool1d(2, stride=2)`
  * `Conv1d(128, 128, kernel_size=5)`
* **Регрессионная голова (`regression_head`):**
  * `Flatten` -> `Linear(128 * 12, 512)` -> `SiLU` -> `Linear(512, 512)` -> `SiLU` -> `Linear(512, 30)`

---

## 4. Параметры обучения и функция потерь
* **Количество эпох:** `10` (`EPOCHS = 10`).
* **Размер батча:** `64` для `train_loader` (`1 563` батча на эпоху) и `val_loader` (`313` батчей на эпоху); `num_workers=0`, `pin_memory=True` при наличии CUDA.
* **Оптимизатор:** `AdamW` с `lr=1e-3` и `weight_decay=1e-4`.
* **Планировщик learning rate:** `ReduceLROnPlateau(mode="min", factor=0.5, patience=3)` с шагом по валидационному `loss`.
* **Клиппинг градиентов:** `torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)` после `loss.backward()`.

### Функция потерь (`calculate_loss`)
Итоговый лосс вычисляется как взвешенная сумма двух компонент с весами `LAMBDA_PARAM = 1.0` и `LAMBDA_S = 1.0`:

$$\text{Loss} = \lambda_{\text{param}} \cdot \mathcal{L}_{\text{param}} + \lambda_{S} \cdot \mathcal{L}_{S}$$

* **Компонента по параметрам (`loss_param`):** учитывает знаковую симметрию первых 12 элементов через `SIGN_FACTORS` формы `(4096, 30)` (все `2^12 = 4096` комбинаций знаков `±1.0` для узлов `0..11`, множитель `1.0` для `log(Q)`). Для каждого из 4096 кандидатов считается поэлементный `SmoothL1Loss` (`F.smooth_l1_loss(..., reduction="none")`) в нормализованном пространстве, усредняется по 30 параметрам, берётся минимум по кандидатам и среднее по батчу.
* **Компонента по S-параметрам (`loss_s`):** предсказание переводится в исходный масштаб (`prediction_raw = prediction_norm * y_std + y_mean`), через `forward_s_torch(f_hz, prediction_raw)` вычисляются предсказанные комплексные S-параметры `(B, F, 2, 2)`, после чего берётся средний квадрат модуля разности `torch.mean(torch.abs(s_pred_selected - s_true_selected) ** 2)` по компонентам `(0, 0)`, `(1, 0)` и `(1, 1)` (`S11`, `S21`, `S22`) относительно истинных значений из `get_complex_s(x)`.

---

## 5. Валидация и сохранение чекпоинтов
* На каждой эпохе на валидации отслеживаются `loss`, `param_loss`, `s_loss`, `complex_R2`, `magnitude_MAE` (по `S11`, `S21`, `S22`) и метрики параметров из `ref.parameter_metrics` (`diagonal`, `near`, `cross`, `ports`, `q_mape_percent`).
* При уменьшении `val_metrics["loss"]` относительно лучшего значения сохраняется чекпоинт в `/content/best_filter_cnn.pth` (включая `epoch`, `model_state_dict`, `optimizer_state_dict`, `best_val_loss`, `y_mean`, `y_std` и `history`).
```[cite: 9]