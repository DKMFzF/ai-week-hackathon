import type {
  AssemblyState,
  CheckStatus,
  ObjectStatus,
  TrustLevel,
  VersionSource,
} from "./types";

export const SOURCE_LABELS: Record<VersionSource, string> = {
  cst: "Расчёт CST",
  bench: "Замер на стенде",
  synthetic: "Синтетика",
};

export const ASSEMBLY_LABELS: Record<AssemblyState, string> = {
  standalone: "Отдельно",
  in_assembly: "В сборке",
};

export const STATUS_META: Record<
  ObjectStatus,
  { label: string; theme: "success" | "info" | "danger" | "unknown" }
> = {
  ready: { label: "обработан", theme: "success" },
  running: { label: "в работе", theme: "info" },
  error: { label: "ошибка", theme: "danger" },
  draft: { label: "черновик", theme: "unknown" },
};

export const TRUST_META: Record<
  TrustLevel,
  { label: string; dot: "ok" | "warn" | "alert" | "unknown"; theme: "success" | "warning" | "danger" | "unknown" }
> = {
  green: { label: "Доверие высокое", dot: "ok", theme: "success" },
  yellow: { label: "Доверие среднее", dot: "warn", theme: "warning" },
  red: { label: "Доверие низкое", dot: "alert", theme: "danger" },
  unknown: { label: "Доверие не определено", dot: "unknown", theme: "unknown" },
};

export const CHECK_STATUS_LABELS: Record<CheckStatus, string> = {
  pass: "пройдена",
  fail: "не пройдена",
  unknown: "нет данных",
};

function withComma(value: string): string {
  return value.replace(".", ",");
}

/** Частота в ГГц: 12,73. */
export function formatGhz(hz: number | null | undefined, digits = 2): string {
  if (hz === null || hz === undefined || !Number.isFinite(hz)) {
    return "—";
  }
  return withComma((hz / 1e9).toFixed(digits));
}

/** Полоса в МГц: 36. */
export function formatMhz(hz: number | null | undefined, digits = 1): string {
  if (hz === null || hz === undefined || !Number.isFinite(hz)) {
    return "—";
  }
  return withComma((hz / 1e6).toFixed(digits));
}

export function formatNumber(
  value: number | null | undefined,
  digits = 2,
  suffix = "",
): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "—";
  }
  return `${withComma(value.toFixed(digits))}${suffix}`;
}

export function formatDate(iso: string | null | undefined): string {
  if (!iso) {
    return "—";
  }
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return "—";
  }
  return new Intl.DateTimeFormat("ru-RU", {
    day: "2-digit",
    month: "2-digit",
    year: "numeric",
    hour: "2-digit",
    minute: "2-digit",
  }).format(date);
}

/** Компактное время события журнала: «09.12, 14:35». */
export function formatEventTime(iso: string): string {
  const date = new Date(iso);
  if (Number.isNaN(date.getTime())) {
    return "—";
  }
  return new Intl.DateTimeFormat("ru-RU", {
    day: "2-digit",
    month: "2-digit",
    hour: "2-digit",
    minute: "2-digit",
  }).format(date);
}

/** Число со знаком для разницы: «+0,01», «−0,02». */
export function formatSigned(
  value: number | null | undefined,
  digits = 2,
  suffix = "",
): string {
  if (value === null || value === undefined || !Number.isFinite(value)) {
    return "—";
  }
  const rounded = Number(value.toFixed(digits));
  const sign = rounded > 0 ? "+" : rounded < 0 ? "−" : "";
  return `${sign}${Math.abs(rounded).toFixed(digits).replace(".", ",")}${suffix}`;
}

export const JOURNAL_KIND_META: Record<
  string,
  { label: string; theme: "success" | "info" | "danger" | "warning" | "unknown" }
> = {
  "object.created": { label: "объект", theme: "info" },
  "version.created": { label: "версия", theme: "info" },
  "version.rejected": { label: "отказ загрузки", theme: "danger" },
  "run.completed": { label: "расчёт", theme: "success" },
  "run.failed": { label: "ошибка расчёта", theme: "danger" },
  "decision.accepted": { label: "решение", theme: "success" },
};

export const TRUST_RANK: Record<Exclude<TrustLevel, "unknown">, number> = {
  green: 3,
  yellow: 2,
  red: 1,
};

/** Короткий статус запуска для карточки версии. */
export function runStatusLabel(
  status: "done" | "running" | "error" | undefined,
): string {
  if (status === "done") {
    return "расчёт готов";
  }
  if (status === "running") {
    return "расчёт идёт";
  }
  if (status === "error") {
    return "ошибка расчёта";
  }
  return "нет расчёта";
}
