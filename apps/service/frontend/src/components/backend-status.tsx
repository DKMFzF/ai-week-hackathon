"use client";

import { useEffect, useState } from "react";

import { API_BASE_URL, getHealth } from "@/lib/api";
import type { HealthResponse } from "@/lib/types";

type State =
  | { kind: "loading" }
  | { kind: "online"; health: HealthResponse }
  | { kind: "offline"; message: string };

const badges = {
  loading: {
    text: "проверка…",
    className: "border-slate-200 bg-slate-100 text-slate-600",
    dot: "bg-slate-400",
  },
  online: {
    text: "доступен",
    className: "border-emerald-200 bg-emerald-50 text-emerald-700",
    dot: "bg-emerald-500",
  },
  offline: {
    text: "недоступен",
    className: "border-rose-200 bg-rose-50 text-rose-700",
    dot: "bg-rose-500",
  },
} as const;

export function BackendStatus() {
  const [state, setState] = useState<State>({ kind: "loading" });

  useEffect(() => {
    const controller = new AbortController();

    getHealth(controller.signal)
      .then((health) => {
        if (!controller.signal.aborted) {
          setState({ kind: "online", health });
        }
      })
      .catch(() => {
        if (!controller.signal.aborted) {
          setState({
            kind: "offline",
            message: "Бэкенд недоступен. Запустите API и обновите страницу.",
          });
        }
      });

    return () => controller.abort();
  }, []);

  const badge = badges[state.kind];

  return (
    <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h2 className="text-sm font-semibold text-slate-900">Связь с API</h2>
          <p className="mt-1 font-mono text-xs text-slate-500">{API_BASE_URL}</p>
        </div>
        <span
          className={`inline-flex items-center gap-2 rounded-full border px-3 py-1 text-xs font-medium ${badge.className}`}
        >
          <span className={`h-1.5 w-1.5 rounded-full ${badge.dot}`} aria-hidden />
          {badge.text}
        </span>
      </div>

      <dl className="mt-6 grid gap-3 sm:grid-cols-2">
        <Field label="Сервис" value={state.kind === "online" ? state.health.service : "—"} />
        <Field label="Версия" value={state.kind === "online" ? state.health.version : "—"} />
        <Field
          label="Окружение"
          value={state.kind === "online" ? state.health.environment : "—"}
        />
        <Field
          label="Эндпоинт"
          value={state.kind === "online" ? "/api/v1/health" : "не отвечает"}
        />
      </dl>

      {state.kind === "offline" && (
        <p className="mt-4 rounded-lg border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">
          {state.message}
        </p>
      )}
    </section>
  );
}

function Field({ label, value }: { label: string; value: string }) {
  return (
    <div className="rounded-lg bg-slate-50 px-4 py-3">
      <dt className="text-xs uppercase tracking-wide text-slate-500">{label}</dt>
      <dd className="mt-1 font-mono text-sm text-slate-900">{value}</dd>
    </div>
  );
}
