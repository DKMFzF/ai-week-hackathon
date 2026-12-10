"use client";

import { useSearchParams } from "next/navigation";
import { Suspense } from "react";

import { ComparePage } from "@/components/compare-page";
import { PageError, PageLoading } from "@/components/page-state";

/** Сравнение версий: идентификаторы приходят в `?from=` и `?to=`. */
function CompareContent() {
  const searchParams = useSearchParams();
  const fromId = searchParams.get("from");
  const toId = searchParams.get("to");
  if (!fromId || !toId) {
    return <PageError message="Для сравнения нужны идентификаторы обеих версий." />;
  }
  return <ComparePage fromId={fromId} toId={toId} />;
}

export default function CompareRoute() {
  return (
    <Suspense fallback={<PageLoading label="Загружаем версии…" />}>
      <CompareContent />
    </Suspense>
  );
}
