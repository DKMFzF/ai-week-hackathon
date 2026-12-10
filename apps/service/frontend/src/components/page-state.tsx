"use client";

import { Alert, Button, Flex, Spin, Text } from "@gravity-ui/uikit";
import Link from "next/link";
import type { ReactNode } from "react";

export function PageLoading({ label = "Загрузка…" }: { label?: string }) {
  return (
    <Flex alignItems="center" gap="spacing-3" className="page-state">
      <Spin size="m" />
      <Text variant="body-1" color="secondary">
        {label}
      </Text>
    </Flex>
  );
}

export function PageError({
  message,
  backHref = "/",
  backLabel = "К объектам",
  children,
}: {
  message: string;
  backHref?: string;
  backLabel?: string;
  children?: ReactNode;
}) {
  return (
    <Flex direction="column" gap="spacing-4" className="page-state">
      <Alert theme="danger" title="Не удалось открыть страницу" message={message} />
      {children}
      <Flex>
        <Button component={Link} href={backHref} view="outlined">
          {backLabel}
        </Button>
      </Flex>
    </Flex>
  );
}
