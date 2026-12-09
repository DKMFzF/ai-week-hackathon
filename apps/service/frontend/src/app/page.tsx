import { BackendStatus } from "@/components/backend-status";
import { API_BASE_URL } from "@/lib/api";

const capabilities = [
  {
    title: "Матрица связи M",
    text: "14×14 после согласования знаков вместе со схемой связей.",
  },
  {
    title: "Добротность Q",
    text: "Скалярная оценка по отклику фильтра и MAPE на синтетике.",
  },
  {
    title: "Проверки и доверие",
    text: "Паспорт, диапазон, совпадение отклика и устойчивость.",
  },
];

const scenario = [
  "Создать объект и версию фильтра",
  "Загрузить S2P и запустить анализ",
  "Открыть M, Q и наложение S‑параметров",
  "Принять решение и сохранить в истории",
];

export default function Home() {
  return (
    <div className="flex min-h-screen flex-col bg-slate-50 text-slate-900">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto flex w-full max-w-5xl items-center justify-between gap-4 px-6 py-4">
          <div className="flex items-center gap-3">
            <span className="grid h-9 w-9 place-items-center rounded-lg bg-slate-900 text-xs font-semibold text-white">
              СВЧ
            </span>
            <div>
              <p className="text-sm font-semibold">Платформа СВЧ</p>
              <p className="text-xs text-slate-500">Кейс 02 · эквивалентные параметры</p>
            </div>
          </div>
          <span className="rounded-full border border-slate-200 px-3 py-1 text-xs font-medium text-slate-600">
            MVP
          </span>
        </div>
      </header>

      <main className="mx-auto w-full max-w-5xl flex-1 px-6 py-10">
        <p className="text-xs font-semibold uppercase tracking-widest text-slate-500">
          Кейс 02 · 12 резонаторов
        </p>
        <h1 className="mt-3 max-w-2xl text-3xl font-semibold tracking-tight sm:text-4xl">
          Извлечение M и Q из отклика фильтра
        </h1>
        <p className="mt-4 max-w-2xl text-base leading-7 text-slate-600">
          Инженер загружает S2P, получает матрицу связи, добротность и восстановленный отклик.
          Проверки показывают, можно ли доверять результату, а решение сохраняется в истории
          версий.
        </p>

        <div className="mt-8 grid gap-6 lg:grid-cols-[3fr_2fr]">
          <BackendStatus />

          <section className="rounded-xl border border-slate-200 bg-white p-6 shadow-sm">
            <h2 className="text-sm font-semibold text-slate-900">Сценарий MVP</h2>
            <ol className="mt-4 space-y-3">
              {scenario.map((step, index) => (
                <li key={step} className="flex gap-3 text-sm text-slate-600">
                  <span className="grid h-6 w-6 shrink-0 place-items-center rounded-full bg-slate-100 font-mono text-xs text-slate-700">
                    {index + 1}
                  </span>
                  {step}
                </li>
              ))}
            </ol>
          </section>
        </div>

        <section className="mt-6 grid gap-4 sm:grid-cols-3">
          {capabilities.map((item) => (
            <article
              key={item.title}
              className="rounded-xl border border-slate-200 bg-white p-5 shadow-sm"
            >
              <h2 className="text-sm font-semibold text-slate-900">{item.title}</h2>
              <p className="mt-2 text-sm leading-6 text-slate-600">{item.text}</p>
            </article>
          ))}
        </section>
      </main>

      <footer className="border-t border-slate-200 bg-white">
        <div className="mx-auto flex w-full max-w-5xl flex-wrap items-center justify-between gap-3 px-6 py-4 text-xs text-slate-500">
          <span>API: FastAPI · UI: Next.js</span>
          <a
            className="font-medium text-slate-700 underline-offset-4 hover:underline"
            href={`${API_BASE_URL}/docs`}
            target="_blank"
            rel="noreferrer"
          >
            Открыть Swagger
          </a>
        </div>
      </footer>
    </div>
  );
}
