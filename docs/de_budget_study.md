# Бюджет самостоятельной дифференциальной эволюции

Сравнены 2 и 20 поколений DE при `seed=42`, `popsize=1`, на первых 20 файлах
synthetic val и первых 5 EM-dev. Использованы те же эмпирические диапазоны
M/log(Q) с запасом 10%, что и в [исходном сравнении](inference_method_comparison.md).
Границы не согласованы как инженерные. Отдельно запущен вариант `de_nominal`,
добавляющий номинальный M/Q в начальную популяцию; веса CNN не используются.
Это небольшой пилот на первых записях, не независимая финальная оценка.

На одинаковых 20 synthetic-файлах средний комплексный RMSE S при увеличении
бюджета 2 → 20 поколений снизился с 0,35093 до 0,17931; средний cross-MAE —
с 0,007151 до 0,006756, MAPE Q — с 10,77% до 8,53%. У 8 из 20 примеров
cross-MAE выросла. Среднее время увеличилось с 0,082 до 0,517 с на файл.
С номинальным кандидатом при 20 поколениях: RMSE S 0,18638, cross-MAE 0,006637,
MAPE Q 9,63%; это не устанавливает общего преимущества инициализации.

На одинаковых 5 EM-dev средний RMSE S при 2 → 20 поколениях снизился с 0,34320
до 0,15930; при номинальной инициализации и 20 поколениях — 0,16515. Среднее
время DE с 20 поколениями — 4,05 с/файл. Меток M/Q на EM нет. Все 20 synthetic
и 5 EM запусков `de` с 20 поколениями вернули допустимый кандидат без формальной
сходимости; статус `ok` не означает, что найден оптимум. Время зависит от машины.

Полные метрики четырёх групп M, Q и S, диагностика и хеши зафиксированы в
[synthetic-отчёте](results/de-budget20-val.json) и [EM-отчёте](results/de-budget20-em.json).
Для сопоставления с бюджетом 2 использованы соответствующие первые записи
[отчётов предыдущего прогона](inference_method_comparison.md).

```bash
python -m apps.training.case02.compare_methods --checkpoint artifacts/case02/cnn-compact.pt --ranges artifacts/case02/parameter-ranges.json --methods de de_nominal --method-options '{"de":{"seed":42,"maxiter":20,"popsize":1},"de_nominal":{"seed":42,"maxiter":20,"popsize":1}}' --output artifacts/case02/de-budget20-val.json --limit 20
python -m apps.training.case02.compare_methods --checkpoint artifacts/case02/cnn-compact.pt --ranges artifacts/case02/parameter-ranges.json --methods de de_nominal --method-options '{"de":{"seed":42,"maxiter":20,"popsize":1},"de_nominal":{"seed":42,"maxiter":20,"popsize":1}}' --em-root data/ds_filter_12order --em-manifest artifacts/case02/em-splits/dev.json --output artifacts/case02/de-budget20-em.json --limit 5
```
