"use client";

import { useEffect, useState } from "react";

import { NewVersion } from "@/components/new-version";
import { PageError, PageLoading } from "@/components/page-state";
import { getObject } from "@/lib/api";
import type { FilterObject } from "@/lib/types";

type LoadState = { id: string; object?: FilterObject; error?: string };

/** Загрузка паспорта объекта и форма создания новой версии. */
export function NewVersionPage({ objectId, suggestedMethod }: { objectId: string; suggestedMethod?: string | null }) {
  const [state, setState] = useState<LoadState>({ id: objectId });

  useEffect(() => {
    const controller = new AbortController();
    getObject(objectId, controller.signal)
      .then((object) => {
        if (!controller.signal.aborted) {
          setState({ id: objectId, object });
        }
      })
      .catch((caught: unknown) => {
        if (!controller.signal.aborted) {
          setState({
            id: objectId,
            error: caught instanceof Error ? caught.message : "Объект не найден",
          });
        }
      });
    return () => controller.abort();
  }, [objectId]);

  const current = state.id === objectId ? state : null;
  if (current?.error) {
    return <PageError message={current.error} />;
  }
  if (!current?.object) {
    return <PageLoading label="Готовим форму версии…" />;
  }
  return <NewVersion object={current.object} suggestedMethod={suggestedMethod} />;
}
