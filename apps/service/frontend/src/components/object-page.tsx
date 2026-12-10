"use client";

import { useEffect, useState } from "react";

import { ObjectDetail } from "@/components/object-detail";
import { PageError, PageLoading } from "@/components/page-state";
import { getObject } from "@/lib/api";
import type { FilterObject } from "@/lib/types";

type LoadState = { id: string; object?: FilterObject; error?: string };

/** Загрузка объекта по идентификатору из URL и передача данных в карточку. */
export function ObjectPage({ objectId }: { objectId: string }) {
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
    return <PageLoading label="Загружаем объект…" />;
  }
  return <ObjectDetail object={current.object} />;
}
