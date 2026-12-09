"use client";

import { CircleCheck, CircleExclamation, Clock, Cloud } from "@gravity-ui/icons";
import {
  Alert,
  Card,
  DefinitionList,
  Flex,
  Icon,
  Label,
  Text,
} from "@gravity-ui/uikit";
import { useEffect, useState } from "react";

import { API_BASE_URL, getHealth } from "@/lib/api";
import type { HealthResponse } from "@/lib/types";

type State =
  | { kind: "loading" }
  | { kind: "online"; health: HealthResponse }
  | { kind: "offline"; message: string };

export function BackendStatus() {
  const [state, setState] = useState<State>({ kind: "loading" });

  useEffect(() => {
    const controller = new AbortController();

    getHealth(controller.signal)
      .then((health) => {
        if (!controller.signal.aborted) {
          setState({ kind: "online", health });
        }
      })
      .catch(() => {
        if (!controller.signal.aborted) {
          setState({
            kind: "offline",
            message: "Бэкенд недоступен. Запустите API и обновите страницу.",
          });
        }
      });

    return () => controller.abort();
  }, []);

  return (
    <Card view="outlined" padding="spacing-5">
      <Flex direction="column" gap="spacing-4">
        <Flex alignItems="flex-start" justifyContent="space-between" gap="spacing-3" wrap>
          <Flex direction="column" gap="spacing-1">
            <Flex alignItems="center" gap="spacing-2">
              <Icon data={Cloud} size={16} />
              <Text variant="subheader-2">Связь с API</Text>
            </Flex>
            <Text variant="code-1" color="secondary">
              {API_BASE_URL}
            </Text>
          </Flex>
          <StatusBadge kind={state.kind} />
        </Flex>

        <DefinitionList direction="horizontal" responsive>
          <DefinitionList.Item name="Сервис">
            {state.kind === "online" ? state.health.service : "—"}
          </DefinitionList.Item>
          <DefinitionList.Item name="Версия">
            {state.kind === "online" ? state.health.version : "—"}
          </DefinitionList.Item>
          <DefinitionList.Item name="Окружение">
            {state.kind === "online" ? state.health.environment : "—"}
          </DefinitionList.Item>
          <DefinitionList.Item name="Эндпоинт">
            {state.kind === "online" ? "/api/v1/health" : "не отвечает"}
          </DefinitionList.Item>
        </DefinitionList>

        {state.kind === "offline" && (
          <Alert
            theme="danger"
            view="outlined"
            title="Нет связи с бэкендом"
            message={state.message}
          />
        )}
      </Flex>
    </Card>
  );
}

function StatusBadge({ kind }: { kind: State["kind"] }) {
  if (kind === "online") {
    return (
      <Label theme="success" size="s" icon={<Icon data={CircleCheck} size={14} />}>
        доступен
      </Label>
    );
  }
  if (kind === "offline") {
    return (
      <Label theme="danger" size="s" icon={<Icon data={CircleExclamation} size={14} />}>
        недоступен
      </Label>
    );
  }
  return (
    <Label theme="unknown" size="s" icon={<Icon data={Clock} size={14} />}>
      проверка…
    </Label>
  );
}
