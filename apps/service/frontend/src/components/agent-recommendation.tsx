"use client";

import { Alert, Button, Flex, Label, Spin, Text } from "@gravity-ui/uikit";
import Link from "next/link";
import { useCallback, useEffect, useRef, useState } from "react";

import { API_BASE_URL } from "@/lib/api";
import { newVersionHref } from "@/lib/routes";

type Proposal = {
  id: string;
  run_id: string;
  action: string;
  params: Record<string, unknown>;
  explanation: string;
  based_on: string[];
  fallback: boolean;
};
type AgentState = {
  version_id: string;
  status: "idle" | "processing" | "pending" | "complete" | "unavailable" | "error";
  steps: number;
  /** Агент перебрал варианты: повторный подбор вернёт то же действие. */
  exhausted?: boolean;
  last_run_id?: string;
  /** Последняя запущенная операция: report_engineer/report_customer — финальный этап. */
  operation?: string | null;
  message?: string | null;
  proposal: Proposal | null;
  decisions: (Proposal & { outcome: "accepted" | "rejected" })[];
  draft?: { mode: string; reason?: string } | null;
  engineer_report?: AgentReport | null;
  customer_report?: AgentReport | null;
};

type AgentReport = {
  title: string;
  what_computed: string;
  trust_summary: string;
  unreliable_and_caveats: string;
  decision_and_next_step: string;
  fallback: boolean;
};

const ACTIONS: Record<string, string> = {
  accept_result: "Принять результат",
  tune_config: "Повторить расчёт другим методом",
  train_request: "Создать запрос на дообучение",
  remeasure: "Повторить измерение",
  request_cst: "Запросить расчёт CST",
  escalate: "Передать инженеру",
};

export function AgentRecommendation({
  versionId,
  objectId,
  onRunChange,
  onCustomerReportChange,
  autoStart = true,
}: {
  versionId: string;
  objectId?: string;
  onRunChange?: () => void;
  onCustomerReportChange?: (ready: boolean) => void;
  autoStart?: boolean;
}) {
  const [state, setState] = useState<AgentState | null>(null);
  const [connected, setConnected] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const onRunChangeRef = useRef(onRunChange);
  const onCustomerReportChangeRef = useRef(onCustomerReportChange);
  const lastRun = useRef<string | null>(null);
  useEffect(() => { onRunChangeRef.current = onRunChange; }, [onRunChange]);
  useEffect(() => { onCustomerReportChangeRef.current = onCustomerReportChange; }, [onCustomerReportChange]);

  // Единая точка применения состояния: отчёт для заказчика включает кнопку скачивания.
  const applyState = useCallback((next: AgentState) => {
    setState(next);
    onCustomerReportChangeRef.current?.(Boolean(next.customer_report));
  }, []);

  useEffect(() => {
    let stopped = false;
    let socket: WebSocket | null = null;
    let reconnect: ReturnType<typeof setTimeout> | null = null;
    let ping: ReturnType<typeof setInterval> | null = null;
    let retry = 1000;
    const path = `/api/v1/versions/${encodeURIComponent(versionId)}/agent`;
    const connect = () => {
      const address = new URL(`${API_BASE_URL}${path}/ws`);
      address.protocol = address.protocol === "https:" ? "wss:" : "ws:";
      socket = new WebSocket(address.toString());
      socket.onopen = () => {
        if (stopped) return;
        retry = 1000;
        setConnected(true);
        ping = setInterval(() => { if (socket?.readyState === WebSocket.OPEN) socket.send("ping"); }, 15000);
      };
      socket.onmessage = (event) => {
        const message = JSON.parse(event.data) as { type: string; state?: AgentState };
        if (message.type !== "agent.state" || !message.state) return;
        const next = message.state;
        const runId = next.last_run_id ?? next.proposal?.run_id;
        if (runId && lastRun.current && lastRun.current !== runId) onRunChangeRef.current?.();
        if (runId) lastRun.current = runId;
        applyState(next);
        if (next.status === "idle" && autoStart) {
          void fetch(`${API_BASE_URL}${path}/start`, { method: "POST" }).catch(() => {
            if (!stopped) setError("Не удалось запустить рекомендации");
          });
        }
      };
      socket.onclose = () => {
        if (ping) clearInterval(ping);
        if (!stopped) {
          setConnected(false);
          reconnect = setTimeout(connect, retry);
          retry = Math.min(retry * 2, 15000);
        }
      };
    };
    lastRun.current = null;
    connect();
    return () => {
      stopped = true;
      if (reconnect) clearTimeout(reconnect);
      if (ping) clearInterval(ping);
      socket?.close();
    };
  }, [versionId, autoStart, applyState]);

  async function requestImprovement() {
    setBusy(true);
    setError(null);
    try {
      const response = await fetch(`${API_BASE_URL}/api/v1/versions/${encodeURIComponent(versionId)}/agent/suggest?intent=improve`, { method: "POST" });
      if (!response.ok) {
        const body = await response.json().catch(() => null) as { error?: { message?: string } } | null;
        throw new Error(body?.error?.message ?? "Не удалось запросить рекомендацию");
      }
      applyState(await response.json() as AgentState);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Не удалось запросить рекомендацию");
    } finally { setBusy(false); }
  }

  async function decide(outcome: "accepted" | "rejected") {
    if (!state?.proposal) return;
    setBusy(true);
    setError(null);
    try {
      const response = await fetch(`${API_BASE_URL}/api/v1/versions/${encodeURIComponent(versionId)}/agent/decision`, {
        method: "POST", headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ proposal_id: state.proposal.id, outcome }),
      });
      if (!response.ok) throw new Error("Не удалось сохранить решение. Обновите страницу и повторите.");
      applyState(await response.json() as AgentState);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Не удалось сохранить решение");
    } finally { setBusy(false); }
  }

  async function createCustomerReport() {
    setBusy(true);
    setError(null);
    try {
      const response = await fetch(`${API_BASE_URL}/api/v1/versions/${encodeURIComponent(versionId)}/report`, { method: "POST" });
      if (!response.ok) throw new Error("Не удалось подготовить отчёт");
      applyState(await response.json() as AgentState);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Не удалось подготовить отчёт");
    } finally { setBusy(false); }
  }

  const proposal = state?.proposal;
  // Одинаковые возможности на всех страницах: блок зависит только от сохранённого
  // состояния версии, а не от того, открыт он в анализе версии или в карточке объекта.
  const finished = state !== null && ["complete", "error", "unavailable"].includes(state.status);
  const idleWithoutAutostart = state !== null && state.status === "idle" && !autoStart;
  // Повторный подбор не предлагаем, если агент исчерпал варианты: он вернёт то же
  // действие, что уже было предложено (часто это резервное правило).
  const canRequestImprovement =
    state !== null &&
    !state.exhausted &&
    state.steps < 3 &&
    (finished || idleWithoutAutostart);
  // Финал: решения обработаны, показываем зелёный статус без передачи инженеру.
  return (
    <Flex direction="column" gap="spacing-3">
      <Text variant="caption-2" color="secondary" className="eyebrow">ИИ-агент · следующий шаг</Text>
      {!connected && <Text variant="body-1" color="secondary">Подключаемся к рекомендациям…</Text>}
      {state?.draft && <Alert theme="info" title="Черновик запроса на дообучение" message={state.draft.reason ?? "Сохранён для ML-специалиста"} />}
      {/* Финал этапа: все решения агента обработаны и сохранены в истории версии. */}
      {state?.status === "complete" ? (
        <Alert
          theme="success"
          title="Все решения приняты"
          message={
            state.customer_report
              ? "Все рекомендации ИИ-агента выполнены, отчёт для заказчика готов."
              : "Все рекомендации ИИ-агента выполнены, решения инженера сохранены в истории версии."
          }
        />
      ) : (
        state?.message && state.status !== "processing" && <Text>{state.message}</Text>
      )}
      {canRequestImprovement && (
        <Button view="action" disabled={!connected || busy} onClick={() => void requestImprovement()}>
          Подобрать метод с ИИ
        </Button>
      )}
      {state?.status === "processing" && <Flex alignItems="center" gap="spacing-2"><Spin size="s" /><Text>{state.message}</Text></Flex>}
      {proposal && <>
        <Flex alignItems="center" gap="spacing-2" wrap>
          <Text variant="subheader-2">{ACTIONS[proposal.action] ?? proposal.action}</Text>
          {proposal.fallback && <Label theme="warning">Резервное правило</Label>}
        </Flex>
        <Text variant="body-1">{proposal.explanation}</Text>
        {typeof proposal.params.algorithm === "string" && <Text>Метод: {proposal.params.algorithm}</Text>}
        {Array.isArray(proposal.params.caveats) && proposal.params.caveats.length > 0 && <Text>Оговорки: {proposal.params.caveats.join(", ")}</Text>}
        <Flex gap="spacing-2" wrap>
          {proposal.action === "tune_config" && typeof proposal.params.algorithm === "string" && objectId && (
            <Button component={Link} href={newVersionHref(objectId, proposal.params.algorithm)} view="action" disabled={busy}>
              Создать новую версию с этим методом
            </Button>
          )}
          <Button view={proposal.action === "tune_config" && objectId ? "normal" : "action"} disabled={busy} onClick={() => void decide("accepted")}>
            {proposal.action === "tune_config" && objectId ? "Повторить текущую версию" : "Принять"}
          </Button>
        </Flex>
      </>}
      {/* {state?.engineer_report && <Report report={state.engineer_report} />} */}
      {state?.status === "complete" && state.engineer_report && !state.customer_report && (
        <Button disabled={busy} onClick={() => void createCustomerReport()}>Подготовить отчёт для заказчика</Button>
      )}
      {/* {state?.customer_report && <Report report={state.customer_report} />} */}
      {error && <Alert theme="danger" title="Ошибка" message={error} />}
    </Flex>
  );
}

function Report({ report }: { report: AgentReport }) {
  return <Flex direction="column" gap="spacing-2">
    <Text variant="subheader-1">{report.title}</Text>
    <Text>{report.what_computed}</Text>
    <Text>{report.trust_summary}</Text>
    <Text>{report.unreliable_and_caveats}</Text>
    <Text>{report.decision_and_next_step}</Text>
  </Flex>;
}
