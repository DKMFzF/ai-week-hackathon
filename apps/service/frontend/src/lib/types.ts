export type HealthResponse = {
  status: "ok";
  service: string;
  version: string;
  environment: string;
};

export type DependencyState = "ok" | "unavailable" | "not_configured";

export type DependencyStatus = {
  status: DependencyState;
  latency_ms: number | null;
  error: string | null;
};

export type DependenciesHealthResponse = {
  status: "ok" | "degraded";
  valkey: DependencyStatus;
  ydb: DependencyStatus;
};

export type ApiErrorBody = {
  error: {
    code: string;
    message: string;
    details?: unknown;
  };
};

// Раздел «Объекты»: пока API не готов, используем согласованные примеры (см. FE-01).
export type ObjectProcessingStatus = "ready" | "running" | "error" | "draft";

export type FilterVersion = {
  id: string;
  /** Подпись версии под узлом таймлайна, например «Версия 1». */
  label: string;
  /** Пояснение под подписью, например «РАСЧЁТ CST». */
  note: string;
};

export type FilterObject = {
  id: string;
  /** Заголовок объекта, например «Ку-12 канал 1». */
  title: string;
  /** Короткое описание объекта для карточки в списке. */
  description: string;
  status: ObjectProcessingStatus;
  /** Теги карточки, например «Версия 1», «расчёт CST». */
  tags: string[];
  /** Паспорт объекта: «12 резонаторов · f0 12,73 ГГц · полоса 36 МГц». */
  summary: string;
  /** Предложенный ИИ-агентом следующий шаг (stage), например «РАСЧЁТ CST». */
  nextStep: string;
  versions: FilterVersion[];
  activeVersionId: string;
};
