"use client";

import { useSearchParams } from "next/navigation";
import { Suspense } from "react";

import { PageError, PageLoading } from "@/components/page-state";
import { VersionPage } from "@/components/version-page";

/** Анализ версии: идентификатор версии приходит в `?id=`. */
function VersionDetailContent() {
  const versionId = useSearchParams().get("id");
  if (!versionId) {
    return <PageError message="В адресе страницы не указан идентификатор версии." />;
  }
  return <VersionPage versionId={versionId} />;
}

export default function VersionDetailRoute() {
  return (
    <Suspense fallback={<PageLoading label="Загружаем результат расчёта…" />}>
      <VersionDetailContent />
    </Suspense>
  );
}
