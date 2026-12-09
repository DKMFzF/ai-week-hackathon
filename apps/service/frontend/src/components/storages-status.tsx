"use client";

import {
  CircleCheck,
  CircleExclamation,
  Clock,
  Database,
  Xmark,
} from "@gravity-ui/icons";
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

import { getDependenciesHealth } from "@/lib/api";
import type { DependenciesHealthResponse, DependencyStatus } from "@/lib/types";

type State =
  | { kind: "loading" }
  | { kind: "loaded"; data: DependenciesHealthResponse }
  | { kind: "offline" };

export function StoragesStatus() {
  const [state, setState] = useState<State>({ kind: "loading" });

  useEffect(() => {
    const controller = new AbortController();

    getDependenciesHealth(controller.signal)
      .then((data) => {
        if (!controller.signal.aborted) {
          setState({ kind: "loaded", data });
        }
      })
      .catch(() => {
        if (!controller.signal.aborted) {
          setState({ kind: "offline" });
        }
      });

    return () => controller.abort();
  }, []);

  const valkey = state.kind === "loaded" ? state.data.valkey : null;
  const ydb = state.kind === "loaded" ? state.data.ydb : null;

  return (
    <Card view="outlined" padding="spacing-5">
      <Flex direction="column" gap="spacing-4">
        <Flex alignItems="flex-start" justifyContent="space-between" gap="spacing-3" wrap>
          <Flex direction="column" gap="spacing-1">
            <Flex alignItems="center" gap="spacing-2">
              <Icon data={Database} size={16} />
              <Text variant="subheader-2">Хранилища</Text>
            </Flex>
            <Text variant="code-1" color="secondary">
              GET /api/v1/health/dependencies
            </Text>
          </Flex>
          <OverallBadge state={state} />
        </Flex>

        <DefinitionList direction="horizontal" responsive>
          <DefinitionList.Item name="Valkey">
            <StorageValue status={valkey} />
          </DefinitionList.Item>
          <DefinitionList.Item name="YDB">
            <StorageValue status={ydb} />
          </DefinitionList.Item>
        </DefinitionList>

        {state.kind === "offline" && (
          <Alert
            theme="danger"
            view="outlined"
            title="Маршрут недоступен"
            message="Бэкенд не ответил на проверку хранилищ. Убедитесь, что API запущен."
          />
        )}
      </Flex>
    </Card>
  );
}

function OverallBadge({ state }: { state: State }) {
  if (state.kind === "loaded") {
    if (state.data.status === "ok") {
      return (
        <Label theme="success" size="s" icon={<Icon data={CircleCheck} size={14} />}>
          всё доступно
        </Label>
      );
    }
    return (
      <Label theme="warning" size="s" icon={<Icon data={CircleExclamation} size={14} />}>
        деградация
      </Label>
    );
  }
  if (state.kind === "offline") {
    return (
      <Label theme="danger" size="s" icon={<Icon data={Xmark} size={14} />}>
        нет ответа
      </Label>
    );
  }
  return (
    <Label theme="unknown" size="s" icon={<Icon data={Clock} size={14} />}>
      проверка…
    </Label>
  );
}

function StorageValue({ status }: { status: DependencyStatus | null }) {
  if (status === null) {
    return (
      <Text variant="body-1" color="secondary">
        —
      </Text>
    );
  }

  if (status.status === "ok") {
    return (
      <Flex alignItems="center" gap="spacing-2" wrap>
        <Label theme="success" size="s" icon={<Icon data={CircleCheck} size={14} />}>
          доступно
        </Label>
        {status.latency_ms !== null && (
          <Text variant="code-1" color="secondary">
            {status.latency_ms.toFixed(1)} мс
          </Text>
        )}
      </Flex>
    );
  }

  if (status.status === "not_configured") {
    return (
      <Label theme="unknown" size="s" icon={<Icon data={Clock} size={14} />}>
        не настроено
      </Label>
    );
  }

  return (
    <Flex direction="column" gap="spacing-1">
      <Label theme="danger" size="s" icon={<Icon data={CircleExclamation} size={14} />}>
        недоступно
      </Label>
      {status.error && (
        <Text variant="code-1" color="danger">
          {status.error}
        </Text>
      )}
    </Flex>
  );
}
