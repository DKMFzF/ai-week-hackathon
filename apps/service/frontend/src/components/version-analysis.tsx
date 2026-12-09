"use client";

import { Button, Flex, Text } from "@gravity-ui/uikit";
import Link from "next/link";

import type { FilterObject, FilterVersion } from "@/lib/types";

type TrustTone = "ok" | "warn";

const TRUST_CHECKS: { label: string; tone: TrustTone }[] = [
  { label: "Условия совпадают с паспортом", tone: "ok" },
  { label: "Параметры в обученных диапазонах", tone: "ok" },
  { label: "График восстановлен", tone: "ok" },
  { label: "Устойчивость: связь 4–9 плавает", tone: "warn" },
];

type ResonatorTone = "neutral" | "alert" | "warn";

const RESONATOR_TONES: Record<number, ResonatorTone> = {
  3: "alert",
  6: "warn",
};

const RESONATOR_COUNT = 12;

/**
 * Страница анализа версии фильтра. Вёрстка повторяет макет: крупный блок
 * графика слева, карточка доверия справа, схема резонаторов и расширенный
 * анализ во второй строке. Содержимое — заглушка до подключения API.
 */
export function VersionAnalysis({
  object,
  version,
}: {
  object: FilterObject;
  version: FilterVersion;
}) {
  const index = object.versions.findIndex((item) => item.id === version.id);
  const previous = index > 0 ? object.versions[index - 1] : undefined;
  // 1-based номер предыдущей версии (для кнопки сравнения).
  const previousNumber = index;

  return (
    <div className="analysis">
      <Flex
        className="analysis__head"
        alignItems="flex-start"
        justifyContent="space-between"
        gap="spacing-4"
        wrap
      >
        <Flex direction="column" gap="spacing-1">
          <Text as="h1" variant="display-2">
            {version.label} · анализ
          </Text>
          <Text variant="body-2" color="secondary">
            Модель «Извлечение M и Q» v1.3 · 0,4 с
          </Text>
        </Flex>
        {previous && (
          <Button
            component={Link}
            href={`/objects/${object.id}/compare/${previous.id}/${version.id}`}
            view="outlined"
            size="l"
          >
            Сравнить с версией {previousNumber}
          </Button>
        )}
      </Flex>

      <div className="analysis__grid">
        <div className="surface surface_gray analysis__chart">
          <Flex direction="column" gap="spacing-2" height="100%">
            <Text variant="caption-2" color="secondary" className="eyebrow">
              ГРАФИК S11, S21
            </Text>
            <Text variant="body-1" color="secondary">
              исходный и восстановленный поверх друг друга, точка наибольшего расхождения
            </Text>
            <div className="analysis__chart-area" />
          </Flex>
        </div>

        <div className="surface surface_white">
          <Flex direction="column" gap="spacing-5">
            <Flex direction="column" gap="spacing-2">
              <Flex alignItems="center" gap="spacing-3">
                <span className="dot dot_ok" aria-hidden />
                <Text variant="subheader-2">Доверие высокое</Text>
              </Flex>
              <Text variant="body-1" color="secondary">
                матрица верна с вероятностью 97% по калибровке
              </Text>
            </Flex>
            <div className="analysis__checks">
              {TRUST_CHECKS.map((check) => (
                <Flex
                  key={check.label}
                  className="analysis__check"
                  alignItems="center"
                  justifyContent="space-between"
                  gap="spacing-3"
                >
                  <Text variant="body-1">{check.label}</Text>
                  <span
                    className={`dot ${check.tone === "ok" ? "dot_ok" : "dot_warn"}`}
                    aria-hidden
                  />
                </Flex>
              ))}
            </div>
          </Flex>
        </div>

        <div className="surface surface_white">
          <Flex direction="column" gap="spacing-5">
            <Text variant="caption-2" color="secondary" className="eyebrow">
              СХЕМА РЕЗОНАТОРОВ · ЦВЕТ = РАССТРОЙКА
            </Text>
            <div className="analysis__resonator-grid">
              {Array.from({ length: RESONATOR_COUNT }, (_, i) => {
                const number = i + 1;
                const tone = RESONATOR_TONES[number] ?? "neutral";
                return (
                  <span key={number} className={`analysis__resonator analysis__resonator_${tone}`}>
                    {number}
                  </span>
                );
              })}
            </div>
          </Flex>
        </div>

        <div className="surface surface_gray">
          <Flex direction="column" gap="spacing-2">
            <Text variant="caption-2" color="secondary" className="eyebrow">
              РАСШИРЕННЫЙ АНАЛИЗ ›
            </Text>
            <Text variant="body-1">
              устойчивость, чувствительность, виртуальная настройка, протокол
            </Text>
          </Flex>
        </div>
      </div>
    </div>
  );
}
