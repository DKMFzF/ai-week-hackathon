"use client";

import { Button, Flex, Text } from "@gravity-ui/uikit";

import type { FilterObject, FilterVersion } from "@/lib/types";

type CompareTone = "ok" | "unknown";

const COMPARE_ROWS: {
  requirement: string;
  limit: string;
  left: string;
  right: string;
  tone: CompareTone;
}[] = [
  { requirement: "Потери в полосе", limit: "≤ 0,8 дБ", left: "1,1 дБ", right: "0,7 дБ", tone: "ok" },
  {
    requirement: "Отражение в полосе",
    limit: "≤ −20 дБ",
    left: "−14 дБ",
    right: "−21 дБ",
    tone: "ok",
  },
  {
    requirement: "Затухание на краю",
    limit: "≥ 40 дБ",
    left: "42 дБ",
    right: "41 дБ",
    tone: "ok",
  },
  {
    requirement: "Неравномерность",
    limit: "≤ 0,3 дБ",
    left: "—",
    right: "нет данных",
    tone: "unknown",
  },
];

function versionNumber(version: FilterVersion): string {
  return version.label.replace(/\D/g, "") || version.label;
}

/**
 * Страница сравнения двух версий фильтра. Вёрстка повторяет макет: крупный
 * блок наложения графиков слева, таблица требований ТЗ справа, снизу — блок
 * «что изменилось в модели». Данные — заглушка до подключения API.
 */
export function VersionCompare({
  fromVersion,
  toVersion,
}: {
  object: FilterObject;
  fromVersion: FilterVersion;
  toVersion: FilterVersion;
}) {
  return (
    <div className="compare">
      <Flex
        className="compare__head"
        alignItems="flex-start"
        justifyContent="space-between"
        gap="spacing-4"
        wrap
      >
        <Flex direction="column" gap="spacing-1">
          <Text as="h1" variant="display-2">
            {fromVersion.label} → {toVersion.label}
          </Text>
          <Text variant="body-2" color="secondary">
            Матрицы сравниваются после согласования знаков
          </Text>
        </Flex>
        <Flex gap="spacing-3" wrap>
          <Button view="outlined" size="l">
            Ещё настройка
          </Button>
          <Button view="contrast" size="l">
            Допустить к сборке
          </Button>
        </Flex>
      </Flex>

      <div className="compare__grid">
        <div className="surface surface_gray compare__chart">
          <Flex direction="column" gap="spacing-2" height="100%">
            <Text variant="caption-2" color="secondary" className="eyebrow">
              НАЛОЖЕНИЕ ГРАФИКОВ
            </Text>
            <Text variant="body-1" color="secondary">
              S21 и S11 версии {versionNumber(fromVersion)} и версии {versionNumber(toVersion)} на
              общей сетке частот
            </Text>
            <div className="compare__chart-area" />
          </Flex>
        </div>

        <div className="surface surface_white">
          <div className="compare__table">
            <div className="compare__row compare__row_head">
              <span className="compare__cell">Требование ТЗ, ред. 2</span>
              <span className="compare__cell">Предел</span>
              <span className="compare__cell">{fromVersion.label}</span>
              <span className="compare__cell">{toVersion.label}</span>
              <span className="compare__cell" aria-hidden />
            </div>
            {COMPARE_ROWS.map((row) => (
              <div key={row.requirement} className="compare__row">
                <span className="compare__cell compare__cell_primary">{row.requirement}</span>
                <span className="compare__cell">{row.limit}</span>
                <span className="compare__cell">{row.left}</span>
                <span className="compare__cell compare__cell_value">{row.right}</span>
                <span className="compare__cell">
                  <span
                    className={`dot ${row.tone === "ok" ? "dot_ok" : "dot_unknown"}`}
                    aria-hidden
                  />
                </span>
              </div>
            ))}
          </div>
        </div>
      </div>

      <div className="surface surface_gray">
        <Flex direction="column" gap="spacing-2">
          <Text variant="caption-2" color="secondary" className="eyebrow">
            ЧТО ИЗМЕНИЛОСЬ В МОДЕЛИ
          </Text>
          <Text variant="body-1">
            расстройка резонатора 3: было +0,42, стало +0,03 · остальные изменения меньше порога
            шума
          </Text>
        </Flex>
      </div>
    </div>
  );
}
