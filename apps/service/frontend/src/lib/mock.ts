import type { FilterObject } from "./types";

/**
 * Демонстрационные объекты раздела «Объекты».
 *
 * Пока эндпоинты объектов не готовы, интерфейс работает по согласованным примерам
 * (см. ARCH-02, FE-01). Позже эти данные заменяются на ответы реального API.
 */
export const MOCK_OBJECTS: FilterObject[] = [
  {
    id: "ku-12-channel-1",
    title: "Ку-12 канал 1",
    description: "Рабочий образец: расчёт CST, образец №4 и замер после настройки",
    status: "ready",
    tags: ["Версия 1", "расчёт CST"],
    summary: "12 резонаторов · f0 12,73 ГГц · полоса 36 МГц",
    nextStep: "РАСЧЁТ CST",
    versions: [
      { id: "v1", label: "Версия 1", note: "РАСЧЁТ CST" },
      { id: "v2", label: "Версия 2", note: "ОБРАЗЕЦ №4" },
      { id: "v3", label: "Версия 3", note: "ПОСЛЕ НАСТРОЙКИ" },
    ],
    activeVersionId: "v3",
  },
  {
    id: "ku-12-channel-2",
    title: "Ку-12 канал 2",
    description: "Ответвитель на 12 резонаторов, ожидает загрузки отклика",
    status: "running",
    tags: ["Версия 1", "расчёт CST"],
    summary: "12 резонаторов · f0 12,80 ГГц · полоса 34 МГц",
    nextStep: "ОБРАЗЕЦ №1",
    versions: [
      { id: "v1", label: "Версия 1", note: "РАСЧЁТ CST" },
      { id: "v2", label: "Версия 2", note: "ОБРАЗЕЦ №2" },
    ],
    activeVersionId: "v2",
  },
  {
    id: "ka-10-prototype",
    title: "Ка-10 прототип",
    description: "Опытный образец на 10 резонаторов, доверие среднее",
    status: "draft",
    tags: ["Версия 1", "расчёт CST"],
    summary: "10 резонаторов · f0 11,95 ГГц · полоса 42 МГц",
    nextStep: "РАСЧЁТ CST",
    versions: [{ id: "v1", label: "Версия 1", note: "РАСЧЁТ CST" }],
    activeVersionId: "v1",
  },
  {
    id: "ku-8-bench",
    title: "Ку-8 стенд",
    description: "Стендовый образец, отклик не сошёлся с моделью",
    status: "error",
    tags: ["Версия 1", "расчёт CST"],
    summary: "8 резонаторов · f0 13,10 ГГц · полоса 28 МГц",
    nextStep: "ПОВТОРНЫЙ ЗАМЕР",
    versions: [
      { id: "v1", label: "Версия 1", note: "РАСЧЁТ CST" },
      { id: "v2", label: "Версия 2", note: "ОБРАЗЕЦ №1" },
    ],
    activeVersionId: "v2",
  },
  {
    id: "ku-12-channel-3",
    title: "Ку-12 канал 3",
    description: "Третий канал серии, готов к повторному замеру",
    status: "ready",
    tags: ["Версия 1", "расчёт CST"],
    summary: "12 резонаторов · f0 12,66 ГГц · полоса 35 МГц",
    nextStep: "ПОСЛЕ НАСТРОЙКИ",
    versions: [
      { id: "v1", label: "Версия 1", note: "РАСЧЁТ CST" },
      { id: "v2", label: "Версия 2", note: "ОБРАЗЕЦ №5" },
      { id: "v3", label: "Версия 3", note: "ПОСЛЕ НАСТРОЙКИ" },
    ],
    activeVersionId: "v3",
  },
];

export function getObject(id: string): FilterObject | undefined {
  return MOCK_OBJECTS.find((object) => object.id === id);
}
