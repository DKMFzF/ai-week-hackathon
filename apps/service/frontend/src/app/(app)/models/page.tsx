"use client";

import { Button, Flex, Text } from "@gravity-ui/uikit";
import { useRef, useState } from "react";

import { SParametersChart } from "@/components/s-parameters-chart";
import { compareModels } from "@/lib/api";
import type { ModelComparison, ModelComparisonRow } from "@/lib/types";

const number = new Intl.NumberFormat("ru-RU", { maximumSignificantDigits: 5 });
const seconds = new Intl.NumberFormat("ru-RU", { maximumFractionDigits: 2 });

type SuccessfulModel = Extract<ModelComparisonRow, { status: "ok" }>;

function downloadResult(result: ModelComparison, model: SuccessfulModel) {
  const body = JSON.stringify({
    source: result.filename,
    method: model.title,
    f_hz: result.frequencies_hz,
    M: model.matrix,
    Q: model.q,
    S: model.s_reconstructed,
  });
  const url = URL.createObjectURL(new Blob([body], { type: "application/json" }));
  const link = document.createElement("a");
  link.href = url;
  link.download = `${result.filename.replace(/\.s2p$/i, "")}-${model.title}.json`;
  link.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 0);
}

export default function ModelsPage() {
  const input = useRef<HTMLInputElement>(null);
  const [result, setResult] = useState<ModelComparison>();
  const [selected, setSelected] = useState<string>();
  const [pending, setPending] = useState(false);
  const [error, setError] = useState<string>();

  async function analyze(file: File) {
    setPending(true);
    setResult(undefined);
    setSelected(undefined);
    setError(undefined);
    try {
      setResult(await compareModels(file));
    } catch (err) {
      setError(err instanceof Error ? err.message : "Не удалось обработать файл");
    } finally {
      setPending(false);
    }
  }

  const successful = result?.models.filter((model): model is SuccessfulModel => model.status === "ok");
  const plotted = successful?.find((model) => model.id === selected) ?? successful?.[0];

  return (
    <div className="models">
      <Text as="h1" variant="display-2">Сравнение моделей</Text>
      <div className="surface surface_white models__detail">
        <Flex direction="column" gap="spacing-4" alignItems="flex-start">
          <Text variant="body-2" color="secondary">
            Загрузите один файл S2P. M4s, M2, CNN-TRF, Q и Qc автоматически обработают его на сервере.
          </Text>
          <input
            ref={input}
            type="file"
            accept=".s2p"
            aria-label="Файл S2P"
            hidden
            disabled={pending}
            onChange={(event) => {
              const file = event.currentTarget.files?.[0];
              event.currentTarget.value = "";
              if (file) void analyze(file);
            }}
          />
          <Button view="contrast" size="l" disabled={pending} onClick={() => input.current?.click()}>
            {pending ? "Идёт расчёт…" : "Загрузить .s2p"}
          </Button>
          {pending && <p role="status">Сравниваем результаты пяти методов. Первый запуск может занять дольше.</p>}
          {error && <p role="alert">{error}</p>}
        </Flex>
      </div>

      {result && (
        <div className="surface surface_white models__detail">
          <Text as="h2" variant="header-1">{result.filename} · {result.n_points} точек</Text>
          <div className="models__table-wrap">
            <table className="models__table">
              <thead>
                <tr><th scope="col">Метод</th><th scope="col">MAE модуля</th><th scope="col">Комплексный RMSE</th><th scope="col">Qᵤ</th><th scope="col">Время, с</th></tr>
              </thead>
              <tbody>
                {result.models.map((model) => (
                  <tr key={model.id}>
                    <th scope="row">
                      {model.status === "ok" ? (
                        <Button view={model.id === plotted?.id ? "normal" : "flat"} aria-pressed={model.id === plotted?.id} onClick={() => setSelected(model.id)}>
                          {model.title}
                        </Button>
                      ) : model.title}
                    </th>
                    {model.status === "ok" ? (
                      <>
                        <td>{number.format(model.mae_mag)}</td><td>{number.format(model.complex_rmse)}</td>
                        <td>{number.format(model.q)}</td><td>{seconds.format(model.seconds)}</td>
                      </>
                    ) : <td colSpan={4}>{model.message}</td>}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          {plotted && (
            <>
              <Text as="h3" variant="subheader-2">Измеренный и восстановленный отклик · {plotted.title}</Text>
              {plotted.selected_branch && (
                <Text variant="body-1" color="secondary">
                  M4s выбрал {plotted.selected_branch === "homotopy" ? "ветвь с гомотопией" : "обычное уточнение LM"}.
                </Text>
              )}
              {plotted.trf_converged === false && (
                <Text variant="body-1" color="secondary">Показана оценка CNN-TRF при достижении лимита итераций.</Text>
              )}
              <SParametersChart chart={plotted.chart} />
              <Button onClick={() => downloadResult(result, plotted)}>Скачать M, Qᵤ и S</Button>
            </>
          )}
        </div>
      )}
    </div>
  );
}
