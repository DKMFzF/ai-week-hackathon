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

// --- Объекты и версии -------------------------------------------------------

export type ObjectStatus = "ready" | "running" | "error" | "draft";
export type TrustLevel = "green" | "yellow" | "red" | "unknown";
export type VersionSource = "cst" | "bench" | "synthetic";
export type AssemblyState = "standalone" | "in_assembly";
export type CheckStatus = "pass" | "fail" | "unknown";
export type ResonatorLevel = "neutral" | "warn" | "alert";

export type VersionSummary = {
  id: string;
  /** Подпись версии под узлом таймлайна, например «Версия 1». */
  label: string;
  /** Пояснение под подписью, например «РАСЧЁТ CST». */
  note: string;
  source: VersionSource | null;
  sample_no: string | null;
  assembly_state: AssemblyState | null;
  change_note: string | null;
  s2p_filename: string | null;
  created_at: string;
  status: ObjectStatus;
  trust: TrustLevel | null;
};

export type FilterObject = {
  id: string;
  name: string;
  n_resonators: number;
  f0_hz: number;
  bw_hz: number;
  channel_no: number | null;
  parent_assembly_id: string | null;
  topology: number[][];
  /** Паспорт объекта: «12 резонаторов · f0 12,73 ГГц · полоса 36 МГц». */
  summary: string;
  created_at: string;
  status: ObjectStatus;
  last_trust: TrustLevel | null;
  /** Последняя версия допущена инженером к сборке решением «допуск к сборке». */
  confirmed: boolean;
  versions: VersionSummary[];
};

export type RunInfo = {
  id: string;
  model: string;
  status: "done" | "running" | "error";
  trust: TrustLevel | null;
  trust_reason: string | null;
  duration_ms: number | null;
  error_text: string | null;
  created_at: string;
};

export type CheckInfo = {
  kind: "conditions" | "ranges" | "reconstruction" | "stability";
  title: string;
  status: CheckStatus;
  value: number | null;
  threshold: number | null;
  reason: string;
};

export type MaxDeviation = {
  index: number;
  frequency_hz: number;
  series: "S11" | "S21";
  delta_db: number;
  linear_error: number;
};

export type ChartData = {
  frequencies_hz: number[];
  s11_measured_db: number[];
  s21_measured_db: number[];
  s11_restored_db: number[];
  s21_restored_db: number[];
  max_deviation: MaxDeviation;
};

export type ModelComparisonRow = { id: string; title: string } & (
  | { status: "error"; message: string }
  | {
      status: "ok";
      matrix: number[][];
      q: number;
      mae_mag: number;
      complex_rmse: number;
      seconds: number;
      selected_branch: "lm" | "homotopy" | null;
      trf_converged: boolean | null;
      chart: ChartData;
      s_reconstructed: { real: number[][][]; imag: number[][][] };
    }
);

export type ModelComparison = {
  filename: string;
  n_points: number;
  frequencies_hz: number[];
  models: ModelComparisonRow[];
};

export type ResonatorInfo = {
  number: number;
  detuning: number;
  level: ResonatorLevel;
};

export type AnalysisMetrics = {
  q: number | null;
  insertion_loss_db: number | null;
  return_loss_db: number | null;
  ripple_db: number | null;
  in_band_points: number | null;
  measured_f0_hz: number | null;
  measured_bw_hz: number | null;
  response_rms: number | null;
  max_abs_error: number | null;
  q_relative_change: number | null;
  n_points: number | null;
};

export type Analysis = {
  model: string;
  model_title: string;
  n_resonators: number;
  trust: TrustLevel;
  trust_reason: string;
  metrics: AnalysisMetrics;
  checks: CheckInfo[];
  chart: ChartData;
  matrix: {
    size: number;
    n_resonators: number;
    q: number;
    values: number[][];
  };
  resonators: ResonatorInfo[];
};

export type VersionDetail = {
  id: string;
  object_id: string;
  label: string;
  note: string;
  source: VersionSource | null;
  sample_no: string | null;
  assembly_state: AssemblyState | null;
  change_note: string | null;
  s2p_filename: string | null;
  created_at: string;
  object: FilterObject;
  run: RunInfo | null;
  analysis: Analysis | null;
};

export type ObjectCreatePayload = {
  name: string;
  n_resonators: number;
  f0_hz: number;
  bw_hz: number;
  channel_no?: number | null;
  parent_assembly_id?: string | null;
  topology?: number[][] | null;
};

export type MlMethod = {
  id: string;
  title: string;
  available: boolean;
  reason: string | null;
};

export type VersionCreateFields = {
  source: VersionSource;
  sample_no: string;
  assembly_state: AssemblyState;
  change_note: string;
};

// --- Журнал и решения -------------------------------------------------------

export type JournalKind =
  | "object.created"
  | "version.created"
  | "version.rejected"
  | "run.completed"
  | "run.failed"
  | "decision.accepted";

export type JournalEntry = {
  id: string;
  created_at: string;
  kind: JournalKind | string;
  title: string;
  description: string | null;
  object_id: string | null;
  object_name: string | null;
  version_id: string | null;
  version_label: string | null;
  run_id: string | null;
  trust: TrustLevel | null;
  actor: string | null;
};

export type DecisionCreatePayload = {
  action: "accept_for_assembly";
  comment?: string | null;
  compare_with?: string | null;
};

export type DecisionInfo = {
  id: string;
  version_id: string;
  action: string;
  comment: string | null;
  based_on: string | null;
  actor: string | null;
  created_at: string;
};
