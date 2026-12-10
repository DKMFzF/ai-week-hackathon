"use client";

import { Flex, Text } from "@gravity-ui/uikit";

import type { VersionDetail } from "@/lib/types";

const WIDTH = 760;
const HEIGHT = 360;
const PADDING = { left: 56, right: 16, top: 16, bottom: 40 };

type Scale = (value: number) => number;

function interpolate(xs: number[], ys: number[], grid: number[]): number[] {
  const result = new Array<number>(grid.length);
  let index = 0;
  for (let i = 0; i < grid.length; i += 1) {
    const x = grid[i];
    if (x <= xs[0]) {
      result[i] = ys[0];
      continue;
    }
    if (x >= xs[xs.length - 1]) {
      result[i] = ys[ys.length - 1];
      continue;
    }
    while (index < xs.length - 2 && xs[index + 1] < x) {
      index += 1;
    }
    while (index > 0 && xs[index] > x) {
      index -= 1;
    }
    const span = xs[index + 1] - xs[index];
    const ratio = span === 0 ? 0 : (x - xs[index]) / span;
    result[i] = ys[index] + (ys[index + 1] - ys[index]) * ratio;
  }
  return result;
}

function buildPath(xs: number[], ys: number[], x: Scale, y: Scale): string {
  return xs
    .map((value, index) => `${index === 0 ? "M" : "L"}${x(value).toFixed(2)},${y(ys[index]).toFixed(2)}`)
    .join(" ");
}

function formatTick(value: number): string {
  return (value / 1e9).toFixed(2).replace(".", ",");
}

/**
 * Наложение измеренных S11 и S21 двух версий на общую частотную сетку.
 * Значения второй версии интерполируются по дБ, чтобы кривые сравнивались
 * на одной оси даже при разных сетках файлов.
 */
export function CompareChart({ from, to }: { from: VersionDetail; to: VersionDetail }) {
  if (!from.analysis || !to.analysis) {
    return (
      <Flex alignItems="center" justifyContent="center" height="100%">
        <Text variant="body-1" color="secondary">
          Для одной из версий нет результата расчёта
        </Text>
      </Flex>
    );
  }

  const first = from.analysis.chart;
  const second = to.analysis.chart;
  const grid = Array.from(
    new Set([...first.frequencies_hz, ...second.frequencies_hz]),
  ).sort((left, right) => left - right);

  const series = [
    interpolate(first.frequencies_hz, first.s21_measured_db, grid),
    interpolate(first.frequencies_hz, first.s11_measured_db, grid),
    interpolate(second.frequencies_hz, second.s21_measured_db, grid),
    interpolate(second.frequencies_hz, second.s11_measured_db, grid),
  ];

  const xMin = grid[0];
  const xMax = grid[grid.length - 1];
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

  const xTicks = Array.from({ length: 5 }, (_, index) => xMin + ((xMax - xMin) * index) / 4);
  const yTicks = Array.from({ length: 6 }, (_, index) => yMax - ((yMax - yMin) * index) / 5);

  return (
    <Flex direction="column" gap="spacing-3" height="100%">
      <Flex gap="spacing-4" wrap className="chart__legend">
        <span className="chart__legend-item">
          <span className="chart__swatch chart__swatch_from" />
          S21 · {from.label}
        </span>
        <span className="chart__legend-item">
          <span className="chart__swatch chart__swatch_from chart__swatch_dashed" />
          S11 · {from.label}
        </span>
        <span className="chart__legend-item">
          <span className="chart__swatch chart__swatch_to" />
          S21 · {to.label}
        </span>
        <span className="chart__legend-item">
          <span className="chart__swatch chart__swatch_to chart__swatch_dashed" />
          S11 · {to.label}
        </span>
      </Flex>

      <svg
        className="chart"
        viewBox={`0 0 ${WIDTH} ${HEIGHT}`}
        role="img"
        aria-label={`Наложение S11 и S21 версий ${from.label} и ${to.label}`}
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

        <path className="chart__line chart__line_from" d={buildPath(grid, series[0], x, y)} />
        <path
          className="chart__line chart__line_from chart__line_restored"
          d={buildPath(grid, series[1], x, y)}
        />
        <path className="chart__line chart__line_to" d={buildPath(grid, series[2], x, y)} />
        <path
          className="chart__line chart__line_to chart__line_restored"
          d={buildPath(grid, series[3], x, y)}
        />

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
    </Flex>
  );
}
