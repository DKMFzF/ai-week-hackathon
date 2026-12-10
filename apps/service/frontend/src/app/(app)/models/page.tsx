"use client";

import { Plus } from "@gravity-ui/icons";
import { Button, Flex, Icon, Label, Text } from "@gravity-ui/uikit";

type PackageTone = "ok" | "alert" | "unknown";

const MODEL_LIST = [
  { name: "Извлечение M и Q", meta: "Базовый · 3 версии", active: true },
  { name: "Прямой расчёт S", meta: "Базовый · 1 версия" },
  { name: "Проверка ТЗ", meta: "Настройка" },
  { name: "Сравнение версий", meta: "Настройка" },
];

const MODEL_CARDS = [
  { label: "Паспорт", text: "топология, полоса, диапазоны 30 параметров, тип входа" },
  { label: "Метрики", text: "ошибки M по группам, Q, R² на тесте" },
  { label: "Пороги", text: "допустимое расхождение графика" },
  { label: "История версий", text: "v1.1 → v1.2 → v1.3" },
];

const PACKAGE_CHECKS: { label: string; tone: PackageTone }[] = [
  { label: "Контракт", tone: "ok" },
  { label: "Рецепт обучения", tone: "ok" },
  { label: "Паспорт", tone: "ok" },
  { label: "Самопроверки", tone: "alert" },
  { label: "Адаптация", tone: "unknown" },
];

export default function ModelsPage() {
  return (
    <div className="models">
      <Flex
        className="models__head"
        alignItems="flex-start"
        justifyContent="space-between"
        gap="spacing-4"
        wrap
      >
        <Flex direction="column" gap="spacing-1">
          <Text as="h1" variant="display-2">
            Модули
          </Text>
          <Text variant="body-2" color="secondary">
            Базовые модули и настройки
          </Text>
        </Flex>
        <Button view="contrast" size="l">
          <Button.Icon>
            <Icon data={Plus} />
          </Button.Icon>
          Подключить модуль
        </Button>
      </Flex>

      <div className="models__grid">
        <div className="surface surface_white models__list">
          {MODEL_LIST.map((model) => (
            <div
              key={model.name}
              className={model.active ? "models__item models__item_active" : "models__item"}
            >
              <Text variant="subheader-2" className="models__name">
                {model.name}
              </Text>
              <Text variant="caption-2" color="secondary" className="models__meta">
                {model.meta}
              </Text>
            </div>
          ))}
        </div>

        <div className="surface surface_white models__detail">
          <Flex className="models__detail-head" alignItems="center" gap="spacing-3" wrap>
            <Text variant="subheader-2">Извлечение M и Q · v1.3</Text>
            <Label theme="success" size="s">
              принята
            </Label>
          </Flex>
          <div className="models__cards">
            {MODEL_CARDS.map((card) => (
              <div key={card.label} className="surface surface_gray models__card">
                <Text variant="caption-2" color="secondary" className="eyebrow">
                  {card.label}
                </Text>
                <Text variant="body-1" color="secondary">
                  {card.text}
                </Text>
              </div>
            ))}
          </div>
        </div>

        <div className="surface surface_white models__package">
          <Text variant="caption-2" color="secondary" className="eyebrow">
            Новый модуль · Проверка пакета
          </Text>
          <div className="models__checks">
            {PACKAGE_CHECKS.map((check) => (
              <Flex
                key={check.label}
                className="models__check"
                alignItems="center"
                justifyContent="space-between"
                gap="spacing-3"
              >
                <Text variant="body-1">{check.label}</Text>
                <span className={`dot dot_${check.tone}`} aria-hidden />
              </Flex>
            ))}
          </div>
          <Text variant="body-1" color="secondary">
            без самопроверок модуль не принимается
          </Text>
        </div>
      </div>
    </div>
  );
}
