"use client";

import { Alert, Button, Flex, Label, Spin, Text } from "@gravity-ui/uikit";
import Link from "next/link";
import { useEffect, useRef, useState } from "react";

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
  last_run_id?: string;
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

export function AgentRecommendation({ versionId, objectId, onRunChange, autoStart = true }: { versionId: string; objectId?: string; onRunChange?: () => void; autoStart?: boolean }) {
  const [state, setState] = useState<AgentState | null>(null);
  const [connected, setConnected] = useState(false);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const onRunChangeRef = useRef(onRunChange);
  const lastRun = useRef<string | null>(null);
  useEffect(() => { onRunChangeRef.current = onRunChange; }, [onRunChange]);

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
        setState(next);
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
  }, [versionId, autoStart]);

  async function requestImprovement() {
    setBusy(true);
    setError(null);
    try {
      const response = await fetch(`${API_BASE_URL}/api/v1/versions/${encodeURIComponent(versionId)}/agent/suggest?intent=improve`, { method: "POST" });
      if (!response.ok) {
        const body = await response.json().catch(() => null) as { error?: { message?: string } } | null;
        throw new Error(body?.error?.message ?? "Не удалось запросить рекомендацию");
      }
      setState(await response.json() as AgentState);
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
      setState(await response.json() as AgentState);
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
      setState(await response.json() as AgentState);
    } catch (caught) {
      setError(caught instanceof Error ? caught.message : "Не удалось подготовить отчёт");
    } finally { setBusy(false); }
  }

  const proposal = state?.proposal;
  return (
    <Flex direction="column" gap="spacing-3">
      <Text variant="caption-2" color="secondary" className="eyebrow">ИИ-агент · следующий шаг</Text>
      {!connected && <Text variant="body-1" color="secondary">Подключаемся к рекомендациям…</Text>}
      {!autoStart && state && ["idle", "complete", "error", "unavailable"].includes(state.status) && state.steps < 3 && (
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
        <Text variant="caption-1" color="secondary">Основание: {proposal.based_on.join(", ")}</Text>
        <Flex gap="spacing-2" wrap>
          {proposal.action === "tune_config" && typeof proposal.params.algorithm === "string" && objectId && (
            <Button component={Link} href={newVersionHref(objectId, proposal.params.algorithm)} view="action" disabled={busy}>
              Создать новую версию с этим методом
            </Button>
          )}
          <Button view={proposal.action === "tune_config" && objectId ? "normal" : "action"} disabled={busy} onClick={() => void decide("accepted")}>
            {proposal.action === "tune_config" && objectId ? "Повторить текущую версию" : "Принять"}
          </Button>
          <Button disabled={busy} onClick={() => void decide("rejected")}>Отклонить</Button>
        </Flex>
      </>}
      {state?.message && state.status !== "processing" && <Text>{state.message}</Text>}
      {state?.draft && <Alert theme="info" title="Черновик запроса на дообучение" message={state.draft.reason ?? "Сохранён для ML-специалиста"} />}
      {state?.engineer_report && <Report report={state.engineer_report} />}
      {state?.status === "complete" && state.engineer_report && <Button disabled={busy} onClick={() => void createCustomerReport()}>Подготовить отчёт для заказчика</Button>}
      {state?.customer_report && <Report report={state.customer_report} />}
      {!!state?.decisions.length && <Text variant="caption-1" color="secondary">Решений в истории: {state.decisions.length} · обращений агента: {state.steps} из 3</Text>}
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
    {report.fallback && <Text variant="caption-1" color="secondary">Отчёт по резервному шаблону</Text>}
  </Flex>;
}
