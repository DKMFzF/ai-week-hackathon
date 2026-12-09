export type HealthResponse = {
  status: "ok";
  service: string;
  version: string;
  environment: string;
};

export type ApiErrorBody = {
  error: {
    code: string;
    message: string;
    details?: unknown;
  };
};
