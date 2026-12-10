"use client";

import { Flex, Text } from "@gravity-ui/uikit";

import type { ChartData } from "@/lib/types";

const WIDTH = 760;
const HEIGHT = 360;
const PADDING = { left: 56, right: 16, top: 16, bottom: 40 };

type Scale = (value: number) => number;

function buildPath(xs: number[], ys: number[], x: Scale, y: Scale): string {
  return xs
    .map((value, index) => `${index === 0 ? "M" : "L"}${x(value).toFixed(2)},${y(ys[index]).toFixed(2)}`)
    .join(" ");
}

function formatTick(value: number): string {
  return (value / 1e9).toFixed(2).replace(".", ",");
}

/**
 * График S11 и S21: измеренные и восстановленные кривые поверх друг друга и
 * отметка точки наибольшего расхождения. Рисуется на SVG без внешних библиотек,
 * чтобы статический расчёт можно было показать сразу после загрузки файла.
 */
export function SParametersChart({ chart }: { chart: ChartData }) {
  const { frequencies_hz: frequencies, max_deviation: deviation } = chart;
  const series = [
    chart.s11_measured_db,
    chart.s11_restored_db,
    chart.s21_measured_db,
    chart.s21_restored_db,
  ];
  if (frequencies.length < 2) {
    return (
      <Flex alignItems="center" justifyContent="center" height="100%">
        <Text variant="body-1" color="secondary">
          Нет данных для графика
        </Text>
      </Flex>
    );
  }

  const xMin = frequencies[0];
  const xMax = frequencies[frequencies.length - 1];
  const rawMin = series.reduce(
    (minimum, values) => values.reduce((inner, value) => Math.min(inner, value), minimum),
    Number.POSITIVE_INFINITY,
  );
  const yMin = Math.max(-100, Math.floor(rawMin / 20) * 20);
  const yMax = 5;

  const plotWidth = WIDTH - PADDING.left - PADDING.right;
  const plotHeight = HEIGHT - PADDING.top - PADDING.bottom;
  const x: Scale = (value) =>
    PADDING.left + ((value - xMin) / Math.max(1, xMax - xMin)) * plotWidth;
  const y: Scale = (value) =>
    PADDING.top + ((yMax - value) / Math.max(1, yMax - yMin)) * plotHeight;

  const xTicks = Array.from({ length: 5 }, (_, index) =>
    xMin + ((xMax - xMin) * index) / 4,
  );
  const yTicks = Array.from({ length: 6 }, (_, index) => yMax - ((yMax - yMin) * index) / 5);

  const markerX = x(deviation.frequency_hz);
  const markerCurve =
    deviation.series === "S11" ? chart.s11_restored_db : chart.s21_restored_db;
  const markerY = y(markerCurve[deviation.index] ?? yMax);

  return (
    <Flex direction="column" gap="spacing-3" alignItems={"center"} height="100%">
      <Flex gap="spacing-4" wrap className="chart__legend">
        <span className="chart__legend-item">
          <span className="chart__swatch chart__swatch_s11" />
          S11 измеренный
        </span>
        <span className="chart__legend-item">
          <span className="chart__swatch chart__swatch_s11 chart__swatch_dashed" />
          S11 восстановленный
        </span>
        <span className="chart__legend-item">
          <span className="chart__swatch chart__swatch_s21" />
          S21 измеренный
        </span>
        <span className="chart__legend-item">
          <span className="chart__swatch chart__swatch_s21 chart__swatch_dashed" />
          S21 восстановленный
        </span>
        <span className="chart__legend-item">
          <span className="chart__swatch chart__swatch_marker" />
          наибольшее расхождение
        </span>
      </Flex>

      <svg
        className="chart"
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        role="img"
        aria-label="S11 и S21: измеренные и восстановленные кривые"
      >
        {yTicks.map((tick) => (
          <g key={`y-${tick}`}>
            <line
              className="chart__grid"
              x1={PADDING.left}
              x2={WIDTH - PADDING.right}
              y1={y(tick)}
              y2={y(tick)}
            />
            <text className="chart__tick" x={PADDING.left - 8} y={y(tick) + 4} textAnchor="end">
              {tick.toFixed(0)}
            </text>
          </g>
        ))}
        {xTicks.map((tick) => (
          <g key={`x-${tick}`}>
            <line
              className="chart__grid"
              x1={x(tick)}
              x2={x(tick)}
              y1={PADDING.top}
              y2={HEIGHT - PADDING.bottom}
            />
            <text
              className="chart__tick"
              x={x(tick)}
              y={HEIGHT - PADDING.bottom + 18}
              textAnchor="middle"
            >
              {formatTick(tick)}
            </text>
          </g>
        ))}

        <path
          className="chart__line chart__line_s11"
          d={buildPath(frequencies, chart.s11_measured_db, x, y)}
        />
        <path
          className="chart__line chart__line_s11 chart__line_restored"
          d={buildPath(frequencies, chart.s11_restored_db, x, y)}
        />
        <path
          className="chart__line chart__line_s21"
          d={buildPath(frequencies, chart.s21_measured_db, x, y)}
        />
        <path
          className="chart__line chart__line_s21 chart__line_restored"
          d={buildPath(frequencies, chart.s21_restored_db, x, y)}
        />

        <line
          className="chart__marker-line"
          x1={markerX}
          x2={markerX}
          y1={PADDING.top}
          y2={HEIGHT - PADDING.bottom}
        />
        <circle className="chart__marker" cx={markerX} cy={markerY} r={5} />

        <text className="chart__axis" x={WIDTH / 2} y={HEIGHT - 4} textAnchor="middle">
          частота, ГГц
        </text>
        <text
          className="chart__axis"
          x={14}
          y={PADDING.top + plotHeight / 2}
          textAnchor="middle"
          transform={`rotate(-90 14 ${PADDING.top + plotHeight / 2})`}
        >
          дБ
        </text>
      </svg>

      <Text variant="caption-2" color="secondary">
        {deviation.series} · {formatTick(deviation.frequency_hz)} ГГц · расхождение{" "}
        {deviation.delta_db.toFixed(3).replace(".", ",")} дБ
      </Text>
    </Flex>
  );
}
