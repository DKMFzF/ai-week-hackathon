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
