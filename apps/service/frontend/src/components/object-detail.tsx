"use client";

import { Alert, Button, Card, Col, Flex, Label, Row, Spin, Text } from "@gravity-ui/uikit";
import Link from "next/link";
import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";

import { AgentRecommendation } from "@/components/agent-recommendation";
import { VersionTimeline } from "@/components/version-timeline";
import { API_BASE_URL, getVersion } from "@/lib/api";
import {
  ASSEMBLY_LABELS,
  CONFIRMATION_META,
  SOURCE_LABELS,
  TRUST_META,
  CHECK_STATUS_LABELS,
  formatDate,
} from "@/lib/format";
import { newVersionHref, versionHref } from "@/lib/routes";
import type { FilterObject, VersionDetail, VersionSummary } from "@/lib/types";

function versionDescription(version: VersionSummary): string {
  const parts = [
    version.source ? SOURCE_LABELS[version.source] : "Источник не указан",
    version.sample_no ? `образец ${version.sample_no}` : "без номера образца",
    version.assembly_state ? ASSEMBLY_LABELS[version.assembly_state].toLowerCase() : null,
    version.change_note,
    version.s2p_filename ? `файл ${version.s2p_filename}` : "файл .s2p не сохранён",
  ].filter(Boolean);
  return parts.join(" · ");
}

type AgentReportText = {
  title: string;
  what_computed: string;
  trust_summary: string;
  unreliable_and_caveats: string;
  decision_and_next_step: string;
};

/** Секция отчёта ИИ-агента в скачиваемом текстовом файле. */
function reportSection(report: AgentReportText): string[] {
  return [
    "",
    report.title,
    report.what_computed,
    report.trust_summary,
    report.unreliable_and_caveats,
    report.decision_and_next_step,
  ];
}

/**
 * Карточка объекта. Создать версию можно только узлом «Новая версия» на
 * таймлайне; drag&drop и загрузка файла живут на отдельной странице версии.
 * Если у объекта ещё нет версий, интерфейс сразу открывает её создание.
 */
export function ObjectDetail({ object }: { object: FilterObject }) {
  const router = useRouter();
  const latest = object.versions[object.versions.length - 1];
  const confirmation = CONFIRMATION_META[object.confirmed ? "confirmed" : "pending"];
  const [selectedId, setSelectedId] = useState(latest?.id ?? "");
  const selected = object.versions.find((version) => version.id === selectedId) ?? latest;
  const [detail, setDetail] = useState<VersionDetail | null>(null);
  // Отчёт для заказчика готовит ИИ-агент: версия, для которой он уже подготовлен.
  const [customerReportVersionId, setCustomerReportVersionId] = useState<string | null>(null);
  const customerReportReady =
    customerReportVersionId !== null && customerReportVersionId === selected?.id;
  const [reportBusy, setReportBusy] = useState(false);
  const [reportError, setReportError] = useState<string | null>(null);

  useEffect(() => {
    if (!selected?.id) return;
    const versionId = selected.id;
    const controller = new AbortController();
    getVersion(versionId, controller.signal)
      .then(setDetail)
      .catch(() => { if (!controller.signal.aborted) setDetail(null); });
    fetch(`${API_BASE_URL}/api/v1/versions/${encodeURIComponent(versionId)}/agent`, { signal: controller.signal })
      .then((response) => (response.ok ? response.json() : null))
      .then((agent: { customer_report?: unknown } | null) => {
        if (!controller.signal.aborted) {
          setCustomerReportVersionId(agent?.customer_report ? versionId : null);
        }
      })
      .catch(() => { if (!controller.signal.aborted) setCustomerReportVersionId(null); });
    return () => controller.abort();
  }, [selected?.id]);

  async function downloadReport(versionId: string) {
    setReportBusy(true);
    setReportError(null);
    try {
      const version = await getVersion(versionId);
      const response = await fetch(`${API_BASE_URL}/api/v1/versions/${encodeURIComponent(versionId)}/agent`);
      if (!response.ok) throw new Error("Не удалось получить состояние агента");
      const agent = await response.json() as {
        proposal?: { explanation?: string; action?: string; params?: { algorithm?: string }; fallback?: boolean } | null;
        engineer_report?: AgentReportText | null;
        customer_report?: AgentReportText | null;
      };
      const analysis = version.analysis;
      const lines = [
        "ОТЧЁТ ПО РАСЧЁТУ", `Объект: ${version.object.name}`, `Версия: ${version.label} (${version.id})`,
        `Файл: ${version.s2p_filename ?? "не указан"}`, `Метод: ${analysis?.model_title ?? version.run?.model ?? "не указан"}`,
        `Статус запуска: ${version.run?.status ?? "нет расчёта"}`,
        `Доверие: ${analysis ? TRUST_META[analysis.trust].label : version.run?.trust_reason ?? "нет данных"}`,
        ...(analysis ? [analysis.trust_reason, `Q: ${analysis.metrics.q ?? "нет данных"}`,
          `Потери, дБ: ${analysis.metrics.insertion_loss_db ?? "нет данных"}`,
          `Отражение, дБ: ${analysis.metrics.return_loss_db ?? "нет данных"}`,
          `f0 по S21, Гц: ${analysis.metrics.measured_f0_hz ?? "нет данных"}`,
          `Полоса по S21, Гц: ${analysis.metrics.measured_bw_hz ?? "нет данных"}`,
          "", "ПРОВЕРКИ", ...analysis.checks.map((check) => `${check.title}: ${CHECK_STATUS_LABELS[check.status]} · ${check.reason || "нет пояснения"}`)]
          : [version.run?.error_text ?? "Результат расчёта отсутствует."]),
        ...(agent.proposal ? ["", "РЕКОМЕНДАЦИЯ АГЕНТА", agent.proposal.explanation ?? "Нет пояснения",
          ...(agent.proposal.params?.algorithm ? [`Предложенный метод: ${agent.proposal.params.algorithm}`] : []),
          ...(agent.proposal.fallback ? ["Источник: резервное правило"] : [])] : []),
        ...(agent.customer_report ? reportSection(agent.customer_report) : []),
        ...(agent.engineer_report ? reportSection(agent.engineer_report) : []),
      ];
      const url = URL.createObjectURL(new Blob(["\ufeff", lines.join("\n")], { type: "text/plain;charset=utf-8" }));
      const link = document.createElement("a");
      link.href = url;
      link.download = `report-${version.id}.txt`;
      link.click();
      window.setTimeout(() => URL.revokeObjectURL(url), 1000);
    } catch (caught) {
      setReportError(caught instanceof Error ? caught.message : "Не удалось скачать отчёт");
    } finally { setReportBusy(false); }
  }

  useEffect(() => {
    if (object.versions.length === 0) {
      router.replace(newVersionHref(object.id));
    }
  }, [object.id, object.versions.length, router]);

  if (!selected) {
    return (
      <Flex alignItems="center" gap="spacing-3" className="object-detail">
        <Spin size="m" />
        <Text variant="body-1" color="secondary">
          У объекта пока нет версий — открываем создание первой версии…
        </Text>
      </Flex>
    );
  }

  return (
    <div className="object-detail">
      <Flex className="object-detail__head" direction="column" gap="spacing-2">
        <Flex alignItems="center" gap="spacing-3" wrap>
          <Text as="h1" variant="display-2">
            {object.name}
          </Text>
          <Label theme={confirmation.theme} size="s">
            {confirmation.label}
          </Label>
        </Flex>
        <Text variant="body-2" color="secondary">
          {object.summary}
        </Text>
      </Flex>

      <Flex direction="column" alignItems="flex-end" gap="spacing-1">
        <Button
          size="l"
          loading={reportBusy}
          disabled={!customerReportReady || reportBusy}
          title={customerReportReady ? undefined : "Сначала подготовьте отчёт для заказчика в блоке ИИ-агента"}
          onClick={() => void downloadReport(selected.id)}
        >
          Скачать отчёт · {selected.label}
        </Button>
      </Flex>
      {reportError && <Alert theme="danger" title="Не удалось скачать отчёт" message={reportError} />}
      <VersionTimeline
        versions={object.versions}
        activeId={selected.id}
        onSelect={setSelectedId}
        onOpen={(versionId) => router.push(versionHref(versionId))}
        onCreate={() => router.push(newVersionHref(object.id))}
      />

      <Row className="object-detail__sectors" gap="spacing-4">
        <Col size={[12, { m: 6 }]}>
          <Card view="outlined" padding="spacing-5" height="100%">
            <Flex direction="column" gap="spacing-4" height="100%">
              <Flex alignItems="center" justifyContent="space-between" gap="spacing-3" wrap>
                <Flex direction="column" gap="spacing-1">
                  <Text variant="caption-2" color="secondary" className="eyebrow">
                    Данные версии
                  </Text>
                  <Text variant="subheader-2">{selected.label}</Text>
                </Flex>
                {selected.trust && (
                  <Label theme={TRUST_META[selected.trust].theme} size="s">
                    {TRUST_META[selected.trust].label}
                  </Label>
                )}
              </Flex>

              <Text variant="body-1">{versionDescription(selected)}</Text>

              <div className="object-detail__fields">
                <Flex className="object-detail__field" justifyContent="space-between" gap="spacing-3">
                  <Text variant="body-1" color="secondary">
                    Источник
                  </Text>
                  <Text variant="body-1">
                    {selected.source ? SOURCE_LABELS[selected.source] : "—"}
                  </Text>
                </Flex>
                <Flex className="object-detail__field" justifyContent="space-between" gap="spacing-3">
                  <Text variant="body-1" color="secondary">
                    Номер образца
                  </Text>
                  <Text variant="body-1">{selected.sample_no ?? "—"}</Text>
                </Flex>
                <Flex className="object-detail__field" justifyContent="space-between" gap="spacing-3">
                  <Text variant="body-1" color="secondary">
                    Состояние сборки
                  </Text>
                  <Text variant="body-1">
                    {selected.assembly_state
                      ? ASSEMBLY_LABELS[selected.assembly_state]
                      : "—"}
                  </Text>
                </Flex>
                <Flex className="object-detail__field" justifyContent="space-between" gap="spacing-3">
                  <Text variant="body-1" color="secondary">
                    Что изменили
                  </Text>
                  <Text variant="body-1">{selected.change_note ?? "—"}</Text>
                </Flex>
                <Flex className="object-detail__field" justifyContent="space-between" gap="spacing-3">
                  <Text variant="body-1" color="secondary">
                    Файл .s2p
                  </Text>
                  <Text variant="body-1">{selected.s2p_filename ?? "—"}</Text>
                </Flex>
                <Flex className="object-detail__field" justifyContent="space-between" gap="spacing-3">
                  <Text variant="body-1" color="secondary">
                    Создана
                  </Text>
                  <Text variant="body-1">{formatDate(selected.created_at)}</Text>
                </Flex>
              </div>

              <Flex className="object-detail__actions" justifyContent="flex-end" gap="spacing-2">
                <Button
                  component={Link}
                  href={versionHref(selected.id)}
                  view="action"
                >
                  Открыть анализ версии
                </Button>
              </Flex>
            </Flex>
          </Card>
        </Col>

        <Col size={[12, { m: 6 }]}>
          <Card view="outlined" padding="spacing-5" height="100%">
            <Flex direction="column" gap="spacing-3" height="100%">
              {/* {detail?.id === selected.id && (
                <Text variant="body-1" color="secondary">
                  Последний метод: {detail.analysis?.model_title ?? detail.run?.model ?? "расчёт не выполнен"}
                </Text>
              )} */}
              <AgentRecommendation key={selected.id} versionId={selected.id} objectId={object.id} autoStart={false} onRunChange={() => {
                void getVersion(selected.id).then(setDetail).catch(() => setDetail(null));
              }} onCustomerReportChange={(ready) => setCustomerReportVersionId(ready ? selected.id : null)} />
            </Flex>
          </Card>
        </Col>
      </Row>
    </div>
  );
}
