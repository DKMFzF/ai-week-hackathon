"use client";

import { Alert, Button, Flex, Text } from "@gravity-ui/uikit";
import Link from "next/link";

import { SParametersChart } from "@/components/s-parameters-chart";
import {
  ASSEMBLY_LABELS,
  CHECK_STATUS_LABELS,
  SOURCE_LABELS,
  TRUST_META,
  formatDate,
  formatGhz,
  formatMhz,
  formatNumber,
} from "@/lib/format";
import { compareHref } from "@/lib/routes";
import type { CheckInfo, CheckStatus, VersionDetail } from "@/lib/types";

const CHECK_TONES: Record<CheckStatus, string> = {
  pass: "ok",
  fail: "alert",
  unknown: "unknown",
};

function checkReason(check: CheckInfo): string {
  const reason = check.reason?.trim();
  const fallback =
    check.status === "unknown"
      ? "Для этой проверки нет данных."
      : "Расчётный модуль не передал пояснение.";
  return `${CHECK_STATUS_LABELS[check.status]} · ${reason || fallback}`;
}

/**
 * Страница анализа версии: график S11/S21 (измеренный и восстановленный),
 * уровень доверия с четырьмя проверками и схема резонаторов по расстройке.
 * Данные приходят из статичного расчёта бэкенда.
 */
export function VersionAnalysis({ version }: { version: VersionDetail }) {
  const { object, analysis, run } = version;
  const index = object.versions.findIndex((item) => item.id === version.id);
  const previous = index > 0 ? object.versions[index - 1] : undefined;

  const versionMeta = [
    version.source ? SOURCE_LABELS[version.source] : null,
    version.sample_no ? `образец ${version.sample_no}` : null,
    version.assembly_state ? ASSEMBLY_LABELS[version.assembly_state] : null,
    version.change_note,
  ]
    .filter(Boolean)
    .join(" · ");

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
            {analysis ? analysis.model_title : run?.model ?? "Статичный расчёт"} ·{" "}
            {run?.duration_ms != null ? `${(run.duration_ms / 1000).toFixed(2)} с` : "—"}
          </Text>
          {versionMeta && (
            <Text variant="body-1" color="secondary">
              {versionMeta} · {formatDate(version.created_at)}
            </Text>
          )}
        </Flex>
        {previous && (
          <Button
            component={Link}
            href={compareHref(previous.id, version.id)}
            view="outlined"
            size="l"
          >
            Сравнить с версией {index}
          </Button>
        )}
      </Flex>

      {!analysis && (
        <Alert
          theme="danger"
          title={run?.trust_reason ?? "Расчёт не выполнен"}
          message={
            run?.error_text ??
            "Для этой версии нет результата статичного расчёта. Проверьте файл .s2p и повторите загрузку."
          }
        />
      )}

      {analysis && (
        <div className="analysis__grid">
          <div className="surface surface_gray analysis__chart">
            <Flex direction="column" gap="spacing-2" height="100%">
              <Text variant="caption-2" color="secondary" className="eyebrow">
                ГРАФИК S11, S21
              </Text>
              <div className="analysis__chart-area">
                <SParametersChart chart={analysis.chart} />
              </div>
            </Flex>
          </div>

          <div className="surface surface_white">
            <Flex direction="column" gap="spacing-5">
              <Flex direction="column" gap="spacing-2">
                <Flex alignItems="center" gap="spacing-3">
                  <span className={`dot dot_${TRUST_META[analysis.trust].dot}`} aria-hidden />
                  <Text variant="subheader-2">{TRUST_META[analysis.trust].label}</Text>
                </Flex>
                <Text variant="body-1" color="secondary">
                  {analysis.trust_reason}
                </Text>
              </Flex>

              <div className="analysis__metrics">
                <div className="analysis__metric">
                  <Text variant="caption-2" color="secondary" className="eyebrow">
                    Q
                  </Text>
                  <Text variant="subheader-1">{formatNumber(analysis.metrics.q, 0)}</Text>
                </div>
                <div className="analysis__metric">
                  <Text variant="caption-2" color="secondary" className="eyebrow">
                    Потери
                  </Text>
                  <Text variant="subheader-1">
                    {formatNumber(analysis.metrics.insertion_loss_db, 2, " дБ")}
                  </Text>
                </div>
                <div className="analysis__metric">
                  <Text variant="caption-2" color="secondary" className="eyebrow">
                    Отражение
                  </Text>
                  <Text variant="subheader-1">
                    {formatNumber(analysis.metrics.return_loss_db, 1, " дБ")}
                  </Text>
                </div>
                <div className="analysis__metric">
                  <Text variant="caption-2" color="secondary" className="eyebrow">
                    f0 / полоса по S21 (−3 дБ)
                  </Text>
                  <Text variant="subheader-1">
                    {formatGhz(analysis.metrics.measured_f0_hz)} /{" "}
                    {formatMhz(analysis.metrics.measured_bw_hz)} МГц
                  </Text>
                </div>
              </div>

              <div className="analysis__checks">
                {analysis.checks.map((check) => (
                  <Flex
                    key={check.kind}
                    className="analysis__check"
                    alignItems="flex-start"
                    justifyContent="space-between"
                    gap="spacing-3"
                  >
                    <Flex direction="column" gap="spacing-1">
                      <Text variant="body-1">{check.title}</Text>
                      <Text variant="caption-2" color="secondary">
                        {checkReason(check)}
                      </Text>
                    </Flex>
                    <span
                      className={`dot dot_${CHECK_TONES[check.status]}`}
                      aria-hidden
                      title={CHECK_STATUS_LABELS[check.status]}
                    />
                  </Flex>
                ))}
              </div>
            </Flex>
          </div>

          <div className="surface surface_white">
            <Flex direction="column" gap="spacing-5">
              <Flex direction="column" gap="spacing-1">
                <Text variant="caption-2" color="secondary" className="eyebrow">
                  СХЕМА РЕЗОНАТОРОВ · ЦВЕТ = РАССТРОЙКА
                </Text>
                <Text variant="caption-2" color="secondary">
                  красный: |расстройка| ≥ 0,05 · жёлтый: ≥ 0,02
                </Text>
              </Flex>
              <div className="analysis__resonator-grid">
                {analysis.resonators.map((resonator) => (
                  <span
                    key={resonator.number}
                    className={`analysis__resonator analysis__resonator_${resonator.level}`}
                    title={`Резонатор ${resonator.number}: расстройка ${formatNumber(
                      resonator.detuning,
                      3,
                    )}`}
                  >
                    {resonator.number}
                  </span>
                ))}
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
      )}
    </div>
  );
}

