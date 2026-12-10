"use client";

import { useRouter } from "next/navigation";
import { useEffect } from "react";

import { PageLoading } from "@/components/page-state";

/**
 * Старый маршрут создания объекта: теперь используется модальное окно.
 * В статическом экспорте серверных редиректов нет, поэтому уводим на список
 * объектов на клиенте.
 */
export default function LegacyNewObjectPage() {
  const router = useRouter();

  useEffect(() => {
    router.replace("/");
  }, [router]);

  return <PageLoading label="Открываем список объектов…" />;
}

