"use client";

import { useSearchParams } from "next/navigation";
import { Suspense } from "react";

import { ObjectPage } from "@/components/object-page";
import { PageError, PageLoading } from "@/components/page-state";

/** Карточка объекта: идентификатор приходит в query-параметре `?id=`. */
function ObjectDetailContent() {
  const objectId = useSearchParams().get("id");
  if (!objectId) {
    return <PageError message="В адресе страницы не указан идентификатор объекта." />;
  }
  return <ObjectPage objectId={objectId} />;
}

export default function ObjectDetailRoute() {
  return (
    <Suspense fallback={<PageLoading label="Загружаем объект…" />}>
      <ObjectDetailContent />
    </Suspense>
  );
}
