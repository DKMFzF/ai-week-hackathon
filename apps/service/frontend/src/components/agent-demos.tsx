"use client";

import { Alert, Button, Flex, Text } from "@gravity-ui/uikit";
import { useState } from "react";
import { API_BASE_URL } from "@/lib/api";

type DemoInfo = { id: number; title: string; expected_chain: string };
type Demo = {
  title: string;
  steps: { decision: { action: string; explanation: string; params?: Record<string, unknown> } }[];
};

export function AgentDemos() {
  const [list, setList] = useState<DemoInfo[] | null>(null);
  const [demo, setDemo] = useState<Demo | null>(null);
  const [error, setError] = useState<string | null>(null);

  async function loadList() {
    try {
      const response = await fetch(`${API_BASE_URL}/api/v1/agent/demos`);
      if (!response.ok) throw new Error("Не удалось загрузить сценарии");
      setList(await response.json() as DemoInfo[]);
      setError(null);
    } catch (caught) { setError(caught instanceof Error ? caught.message : "Ошибка"); }
  }
  async function loadDemo(id: number) {
    try {
      const response = await fetch(`${API_BASE_URL}/api/v1/agent/demos/${id}`);
      if (!response.ok) throw new Error("Не удалось открыть сценарий");
      setDemo(await response.json() as Demo);
      setError(null);
    } catch (caught) { setError(caught instanceof Error ? caught.message : "Ошибка"); }
  }
  return <Flex direction="column" gap="spacing-3">
    <Text variant="subheader-2">Демонстрационные сценарии</Text>
    <Text color="secondary">Подготовленные примеры не меняют расчёты и решения по изделию.</Text>
    {!list && <Button onClick={() => void loadList()}>Показать 8 сценариев</Button>}
    {list && <Flex gap="spacing-2" wrap>{list.map((item) =>
      <Button key={item.id} onClick={() => void loadDemo(item.id)}>{item.id}</Button>
    )}</Flex>}
    {demo && <Flex direction="column" gap="spacing-2">
      <Text variant="subheader-1">{demo.title}</Text>
      {demo.steps.map((step, index) => <div key={index}>
        <Text>Шаг {index + 1}: {step.decision.action}</Text><br />
        <Text color="secondary">{step.decision.explanation}</Text>
        {typeof step.decision.params?.algorithm === "string" && <Text> · {step.decision.params.algorithm}</Text>}
      </div>)}
    </Flex>}
    {error && <Alert theme="danger" title="Ошибка" message={error} />}
  </Flex>;
}
