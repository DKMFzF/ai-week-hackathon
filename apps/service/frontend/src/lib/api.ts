import type {
  ApiErrorBody,
  DecisionCreatePayload,
  DecisionInfo,
  DependenciesHealthResponse,
  FilterObject,
  HealthResponse,
  JournalEntry,
  MlMethod,
  ModelComparison,
  ObjectCreatePayload,
  VersionDetail,
} from "./types";

export const API_BASE_URL = (
  process.env.NEXT_PUBLIC_API_BASE_URL ?? "http://localhost:8000"
).replace(/\/+$/, "");

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly details?: unknown;

  constructor(message: string, status: number, code: string, details?: unknown) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.details = details;
  }
}

function isApiErrorBody(value: unknown): value is ApiErrorBody {
  if (typeof value !== "object" || value === null || !("error" in value)) {
    return false;
  }
  const error = (value as { error: unknown }).error;
  return (
    typeof error === "object" &&
    error !== null &&
    typeof (error as { code?: unknown }).code === "string" &&
    typeof (error as { message?: unknown }).message === "string"
  );
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let response: Response;
  try {
    response = await fetch(`${API_BASE_URL}${path}`, {
      ...init,
      headers: { Accept: "application/json", ...init?.headers },
      cache: "no-store",
    });
  } catch (caught) {
    // fetch отклоняется без ответа, если API недоступен или запрос заблокировала
    // CORS-политика. Показываем понятную причину вместо «Failed to fetch».
    if (caught instanceof Error && caught.name === "AbortError") throw caught;
    throw new ApiError(
      `Не удалось связаться с API ${API_BASE_URL}. Проверьте, что бэкенд запущен и адрес доступен.`,
      0,
      "network_error",
    );
  }

  if (!response.ok) {
    let body: unknown = null;
    try {
      body = await response.json();
    } catch {
      // Ответ без JSON — используем статус как сообщение.
    }
    if (isApiErrorBody(body)) {
      throw new ApiError(
        body.error.message,
        response.status,
        body.error.code,
        body.error.details,
      );
    }
    throw new ApiError(`HTTP ${response.status}`, response.status, `http_${response.status}`);
  }

  return (await response.json()) as T;
}

/** Список причин отказа из поля details контракта ошибок. */
export function errorIssues(error: unknown): string[] {
  if (!(error instanceof ApiError) || typeof error.details !== "object" || !error.details) {
    return [];
  }
  const issues = (error.details as { issues?: unknown }).issues;
  return Array.isArray(issues) ? issues.filter((item): item is string => typeof item === "string") : [];
}

export function getHealth(signal?: AbortSignal): Promise<HealthResponse> {
  return request<HealthResponse>("/api/v1/health", { signal });
}

export function getDependenciesHealth(
  signal?: AbortSignal,
): Promise<DependenciesHealthResponse> {
  return request<DependenciesHealthResponse>("/api/v1/health/dependencies", { signal });
}

// --- Объекты и версии -------------------------------------------------------

export function listMlMethods(signal?: AbortSignal): Promise<MlMethod[]> {
  return request<MlMethod[]>("/api/v1/ml/methods", { signal });
}

export function compareModels(file: File): Promise<ModelComparison> {
  const body = new FormData();
  body.set("file", file);
  return request<ModelComparison>("/api/v1/ml/compare", { method: "POST", body });
}

export function listObjects(signal?: AbortSignal): Promise<FilterObject[]> {
  return request<FilterObject[]>("/api/v1/objects", { signal });
}

export function getObject(objectId: string, signal?: AbortSignal): Promise<FilterObject> {
  return request<FilterObject>(`/api/v1/objects/${encodeURIComponent(objectId)}`, { signal });
}

export function createObject(payload: ObjectCreatePayload): Promise<FilterObject> {
  return request<FilterObject>("/api/v1/objects", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
}

export function createVersion(objectId: string, form: FormData): Promise<VersionDetail> {
  return request<VersionDetail>(`/api/v1/objects/${encodeURIComponent(objectId)}/versions`, {
    method: "POST",
    body: form,
  });
}

export function getVersion(versionId: string, signal?: AbortSignal): Promise<VersionDetail> {
  return request<VersionDetail>(`/api/v1/versions/${encodeURIComponent(versionId)}`, { signal });
}

export function listJournal(
  objectId?: string,
  signal?: AbortSignal,
): Promise<JournalEntry[]> {
  const query = objectId ? `?object_id=${encodeURIComponent(objectId)}` : "";
  return request<JournalEntry[]>(`/api/v1/journal${query}`, { signal });
}

export function createDecision(
  versionId: string,
  payload: DecisionCreatePayload,
): Promise<DecisionInfo> {
  return request<DecisionInfo>(
    `/api/v1/versions/${encodeURIComponent(versionId)}/decisions`,
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    },
  );
}
