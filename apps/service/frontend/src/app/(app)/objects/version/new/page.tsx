"use client";

import { useSearchParams } from "next/navigation";
import { Suspense } from "react";

import { NewVersionPage } from "@/components/new-version-page";
import { PageError, PageLoading } from "@/components/page-state";

/** Форма новой версии: идентификатор объекта приходит в `?object=`. */
function NewVersionContent() {
  const params = useSearchParams();
  const objectId = params.get("object");
  if (!objectId) {
    return <PageError message="В адресе страницы не указан идентификатор объекта." />;
  }
  return <NewVersionPage objectId={objectId} suggestedMethod={params.get("method")} />;
}

export default function NewVersionRoute() {
  return (
    <Suspense fallback={<PageLoading label="Готовим форму версии…" />}>
      <NewVersionContent />
    </Suspense>
  );
}
