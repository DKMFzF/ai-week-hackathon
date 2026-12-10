"use client";

import { useEffect, useState } from "react";

import { AgentRecommendation } from "@/components/agent-recommendation";
import { PageError, PageLoading } from "@/components/page-state";
import { VersionAnalysis } from "@/components/version-analysis";
import { getVersion } from "@/lib/api";
import type { VersionDetail } from "@/lib/types";

type LoadState = { id: string; version?: VersionDetail; error?: string };

/** Загрузка версии и результата статичного расчёта по идентификатору из URL. */
export function VersionPage({ versionId }: { versionId: string }) {
  const [state, setState] = useState<LoadState>({ id: versionId });

  useEffect(() => {
    const controller = new AbortController();
    getVersion(versionId, controller.signal)
      .then((version) => {
        if (!controller.signal.aborted) {
          setState({ id: versionId, version });
        }
      })
      .catch((caught: unknown) => {
        if (!controller.signal.aborted) {
          setState({
            id: versionId,
            error: caught instanceof Error ? caught.message : "Версия не найдена",
          });
        }
      });
    return () => controller.abort();
  }, [versionId]);

  const current = state.id === versionId ? state : null;
  if (current?.error) {
    return <PageError message={current.error} />;
  }
  if (!current?.version) {
    return <PageLoading label="Загружаем результат расчёта…" />;
  }
  return (
    <>
      <VersionAnalysis version={current.version} />
      <div className="surface surface_white">
        <AgentRecommendation
          versionId={versionId}
          objectId={current.version.object_id}
          onRunChange={() => {
            void getVersion(versionId).then((version) => setState({ id: versionId, version }));
          }}
        />
      </div>
    </>
  );
}
