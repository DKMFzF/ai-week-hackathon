"use client";

import { Alert, Button, Flex, Text } from "@gravity-ui/uikit";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useState } from "react";

import { CompareChart } from "@/components/compare-chart";
import { createDecision } from "@/lib/api";
import {
  SOURCE_LABELS,
  TRUST_META,
  TRUST_RANK,
  formatGhz,
  formatMhz,
  formatNumber,
  formatSigned,
} from "@/lib/format";
import { newVersionHref } from "@/lib/routes";
import type { Analysis, TrustLevel, VersionDetail } from "@/lib/types";

type CompareTone = "ok" | "warn" | "unknown";

type CompareRow = {
  label: string;
  from: string;
  to: string;
  delta: string;
  tone: CompareTone;
};

function metricRow(
  label: string,
  before: number | null,
  after: number | null,
  digits: number,
  suffix: string,
  lowerIsBetter: boolean,
): CompareRow {
  if (before === null || after === null) {
    return { label, from: "—", to: "—", delta: "—", tone: "unknown" };
  }
  const difference = after - before;
  const threshold = 10 ** (-digits) / 2;
  let tone: CompareTone = "unknown";
  if (Math.abs(difference) >= threshold) {
    const improved = lowerIsBetter ? difference < 0 : difference > 0;
    tone = improved ? "ok" : "warn";
  }
  return {
    label,
    from: formatNumber(before, digits, suffix),
    to: formatNumber(after, digits, suffix),
    delta: formatSigned(difference, digits, suffix),
    tone,
  };
}

function trustTone(before: TrustLevel, after: TrustLevel): CompareTone {
  if (before === "unknown" || after === "unknown") return "unknown";
  const difference = TRUST_RANK[after] - TRUST_RANK[before];
  if (difference === 0) {
    return "unknown";
  }
  return difference > 0 ? "ok" : "warn";
}

function buildRows(from: Analysis, to: Analysis): CompareRow[] {
  return [
    metricRow(
      "Потери в полосе",
      from.metrics.insertion_loss_db,
      to.metrics.insertion_loss_db,
      2,
      " дБ",
      true,
    ),
    metricRow(
      "Отражение в полосе",
      from.metrics.return_loss_db,
      to.metrics.return_loss_db,
      1,
      " дБ",
      true,
    ),
    metricRow("Неравномерность", from.metrics.ripple_db, to.metrics.ripple_db, 2, " дБ", true),
    metricRow("Добротность Q", from.metrics.q, to.metrics.q, 0, "", false),
    {
      label: "Центральная частота",
      from: `${formatGhz(from.metrics.measured_f0_hz)} ГГц`,
      to: `${formatGhz(to.metrics.measured_f0_hz)} ГГц`,
      delta:
        from.metrics.measured_f0_hz !== null && to.metrics.measured_f0_hz !== null
          ? formatSigned((to.metrics.measured_f0_hz - from.metrics.measured_f0_hz) / 1e6, 1, " МГц")
          : "—",
      tone: "unknown",
    },
    {
      label: "Полоса",
      from: `${formatMhz(from.metrics.measured_bw_hz)} МГц`,
      to: `${formatMhz(to.metrics.measured_bw_hz)} МГц`,
      delta:
        from.metrics.measured_bw_hz !== null && to.metrics.measured_bw_hz !== null
          ? formatSigned((to.metrics.measured_bw_hz - from.metrics.measured_bw_hz) / 1e6, 1, " МГц")
          : "—",
      tone: "unknown",
    },
    {
      label: "Уровень доверия",
      from: TRUST_META[from.trust].label,
      to: TRUST_META[to.trust].label,
      delta: "—",
      tone: trustTone(from.trust, to.trust),
    },
  ];
}

function describeChanges(from: Analysis, to: Analysis): string[] {
  const changes: string[] = [];
  const before = new Map(from.resonators.map((item) => [item.number, item.detuning]));
  for (const resonator of to.resonators) {
    const previous = before.get(resonator.number) ?? 0;
    if (Math.abs(resonator.detuning - previous) >= 0.005) {
      changes.push(
        `резонатор ${resonator.number}: было ${formatSigned(previous, 3)}, стало ${formatSigned(
          resonator.detuning,
          3,
        )}`,
      );
    }
  }
  if (from.metrics.q !== null && to.metrics.q !== null) {
    const difference = to.metrics.q - from.metrics.q;
    if (Math.abs(difference) >= 1) {
      changes.push(
        `Q: ${formatNumber(from.metrics.q, 0)} → ${formatNumber(to.metrics.q, 0)} (${formatSigned(
          difference,
          0,
        )})`,
      );
    }
  }
  if (from.metrics.insertion_loss_db !== null && to.metrics.insertion_loss_db !== null) {
    const difference = to.metrics.insertion_loss_db - from.metrics.insertion_loss_db;
    if (Math.abs(difference) >= 0.01) {
      changes.push(`потери: ${formatSigned(difference, 2, " дБ")}`);
    }
  }
  return changes;
}

function versionCaption(version: VersionDetail): string {
  return [
    version.source ? SOURCE_LABELS[version.source] : "Источник не указан",
    version.change_note,
  ]
    .filter(Boolean)
    .join(" · ");
}

/**
 * Сравнение двух версий по результатам статичного расчёта: наложение S11/S21,
 * таблица метрик с разницей, изменения расстроек и Q. «Допустить к сборке»
 * записывает решение, журналирует его и открывает создание новой версии.
 */
export function VersionCompare({ from, to }: { from: VersionDetail; to: VersionDetail }) {
  const router = useRouter();
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const ready = Boolean(from.analysis && to.analysis);
  const rows = from.analysis && to.analysis ? buildRows(from.analysis, to.analysis) : [];
  const changes = from.analysis && to.analysis ? describeChanges(from.analysis, to.analysis) : [];

  async function handleAccept() {
    if (!ready || submitting) {
      return;
    }
    setSubmitting(true);
    setError(null);
    try {
      await createDecision(to.id, {
        action: "accept_for_assembly",
        compare_with: from.id,
      });
      router.push(newVersionHref(to.object_id));
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Не удалось записать решение");
      setSubmitting(false);
    }
  }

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
            {from.label} → {to.label}
          </Text>
          <Text variant="body-2" color="secondary">
            Результаты статичного расчёта двух версий: S11/S21, метрики и изменения модели
          </Text>
          <Text variant="caption-2" color="secondary">
            {from.label}: {versionCaption(from)}
          </Text>
          <Text variant="caption-2" color="secondary">
            {to.label}: {versionCaption(to)}
          </Text>
        </Flex>
        <Flex gap="spacing-3" wrap>
          <Button
            component={Link}
            href={newVersionHref(to.object_id)}
            view="outlined"
            size="l"
          >
            Ещё настройка
          </Button>
          <Button
            view="contrast"
            size="l"
            onClick={handleAccept}
            loading={submitting}
            disabled={!ready || submitting}
          >
            Допустить к сборке
          </Button>
        </Flex>
      </Flex>

      {error && <Alert theme="danger" title="Решение не записано" message={error} />}
      {!ready && (
        <Alert
          theme="warning"
          title="Сравнение неполное"
          message="У одной из версий нет результата расчёта, поэтому таблица и график могут быть неполными."
        />
      )}

      <div className="compare__grid">
        <div className="surface surface_gray compare__chart">
          <Flex direction="column" gap="spacing-2" height="100%">
            <Text variant="caption-2" color="secondary" className="eyebrow">
              НАЛОЖЕНИЕ ГРАФИКОВ
            </Text>
            <Text variant="body-1" color="secondary">
              S11 и S21 версии {from.label} и версии {to.label} на общей сетке частот
            </Text>
            <div className="compare__chart-area">
              <CompareChart from={from} to={to} />
            </div>
          </Flex>
        </div>

        <div className="surface surface_white">
          <div className="compare__table">
            <div className="compare__row compare__row_head">
              <span className="compare__cell">Параметр</span>
              <span className="compare__cell">{from.label}</span>
              <span className="compare__cell">{to.label}</span>
              <span className="compare__cell">Δ</span>
              <span className="compare__cell" aria-hidden />
            </div>
            {rows.map((row) => (
              <div key={row.label} className="compare__row">
                <span className="compare__cell compare__cell_primary">{row.label}</span>
                <span className="compare__cell" data-label={from.label}>
                  {row.from}
                </span>
                <span className="compare__cell compare__cell_value" data-label={to.label}>
                  {row.to}
                </span>
                <span className="compare__cell" data-label="Δ">
                  {row.delta}
                </span>
                <span className="compare__cell">
                  <span className={`dot dot_${row.tone}`} aria-hidden />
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
          {changes.length > 0 ? (
            changes.map((change) => (
              <Text key={change} variant="body-1">
                {change}
              </Text>
            ))
          ) : (
            <Text variant="body-1" color="secondary">
              изменения расстроек и Q меньше порога отображения
            </Text>
          )}
          <Text variant="caption-2" color="secondary">
            Сравнение по расстройкам резонаторов и добротности после статичного расчёта.
          </Text>
        </Flex>
      </div>
    </div>
  );
}

