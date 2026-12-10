"use client";

import { useEffect, useState } from "react";

import { PageError, PageLoading } from "@/components/page-state";
import { VersionCompare } from "@/components/version-compare";
import { getVersion } from "@/lib/api";
import type { VersionDetail } from "@/lib/types";

type LoadState = {
  key: string;
  versions?: { from: VersionDetail; to: VersionDetail };
  error?: string;
};

/** Загрузка двух версий и передача их на экран сравнения. */
export function ComparePage({ fromId, toId }: { fromId: string; toId: string }) {
  const key = `${fromId}:${toId}`;
  const [state, setState] = useState<LoadState>({ key });

  useEffect(() => {
    const controller = new AbortController();
    Promise.all([getVersion(fromId, controller.signal), getVersion(toId, controller.signal)])
      .then(([from, to]) => {
        if (!controller.signal.aborted) {
          setState({ key, versions: { from, to } });
        }
      })
      .catch((caught: unknown) => {
        if (!controller.signal.aborted) {
          setState({
            key,
            error: caught instanceof Error ? caught.message : "Версии не найдены",
          });
        }
      });
    return () => controller.abort();
  }, [fromId, toId, key]);

  const current = state.key === key ? state : null;
  if (current?.error) {
    return <PageError message={current.error} />;
  }
  if (!current?.versions) {
    return <PageLoading label="Загружаем версии…" />;
  }
  return <VersionCompare from={current.versions.from} to={current.versions.to} />;
}
