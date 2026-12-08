'use client';

import { useId } from 'react';
import type { QuestionGraph as QuestionGraphData } from '@/lib/api/types';

type Point = [number, number];
type Domain = [number, number];

const WIDTH = 560;
const HEIGHT = 400;
const LINE_COLOR = '#1d4ed8';
const GRID_COLOR = '#e5e7eb';
const INK = '#374151';
const FONT_SIZE = 12;
const CHAR_WIDTH = 6.8; // average glyph width at FONT_SIZE, for overlap estimates
// White outline so text stays readable on top of gridlines and curves.
const HALO = { stroke: '#ffffff', strokeWidth: 3, paintOrder: 'stroke' } as const;

const clamp = (v: number, [min, max]: Domain) => Math.min(max, Math.max(min, v));
const within = (v: number, [min, max]: Domain) => v >= min && v <= max;
const isUsableDomain = ([min, max]: Domain) => Number.isFinite(min) && Number.isFinite(max) && max > min;

// Years stay as "2015"; only five digits and up get separators.
const formatTick = (v: number) => (Math.abs(v) >= 10000 ? v.toLocaleString('en-US') : String(v));

// The 1, 2, 2.5 or 5 times a power of ten that gives at most about 8 intervals.
function niceStep([min, max]: Domain) {
  const raw = (max - min) / 8;
  const magnitude = 10 ** Math.floor(Math.log10(raw));
  return magnitude * ([1, 2, 2.5, 5].find((m) => m * magnitude >= raw) ?? 10);
}

function makeTicks(domain: Domain, requested?: number) {
  const [min, max] = domain;
  // A missing or unusably small step would draw nothing or thousands of lines.
  const step = requested && requested > 0 && (max - min) / requested <= 100 ? requested : niceStep(domain);
  const first = Math.ceil(min / step - 1e-9);
  const last = Math.floor(max / step + 1e-9);
  const values: number[] = [];
  // toFixed removes floating-point noise such as 0.30000000000000004.
  for (let k = first; k <= last; k++) values.push(Number((k * step).toFixed(10)));
  return { step, values };
}

// Label every nth multiple of the step, counted from zero so the labels stay symmetric.
function labelledTicks(
  { step, values }: { step: number; values: number[] },
  pixelsPerUnit: number,
  labelSize: (v: number) => number,
) {
  const needed = Math.max(0, ...values.map(labelSize)) + 4;
  const every = Math.max(1, Math.ceil(needed / (step * pixelsPerUnit)));
  return values.filter((v) => Math.round(v / step) % every === 0);
}

// For irregular (data-derived) ticks: keep each label that clears the previous one.
function nonOverlapping(values: number[], position: (v: number) => number) {
  let edge = -Infinity;
  return values.filter((v) => {
    const half = (formatTick(v).length * CHAR_WIDTH) / 2;
    if (position(v) - half < edge + 6) return false;
    edge = position(v) + half;
    return true;
  });
}

// End of the last stretch of the polyline that is inside the plot, used to place its label.
function lastVisiblePoint(points: Point[], xDomain: Domain, yDomain: Domain): Point | null {
  for (let i = points.length - 1; i > 0; i--) {
    const [ax, ay] = points[i - 1];
    const [bx, by] = points[i];
    // Clip the segment a + t(b - a), t in [0, 1], against both domains.
    let from = 0;
    let to = 1;
    for (const [a, delta, [min, max]] of [
      [ax, bx - ax, xDomain],
      [ay, by - ay, yDomain],
    ] as [number, number, Domain][]) {
      if (delta === 0) {
        if (a < min || a > max) to = -1;
        continue;
      }
      const t1 = (min - a) / delta;
      const t2 = (max - a) / delta;
      from = Math.max(from, Math.min(t1, t2));
      to = Math.min(to, Math.max(t1, t2));
    }
    if (from <= to) return [ax + to * (bx - ax), ay + to * (by - ay)];
  }
  return null;
}

function wrapLabel(label: string, maxChars: number) {
  return label.split(/\s+/).reduce<string[]>((lines, word) => {
    const current = lines[lines.length - 1];
    if (current !== undefined && current.length + word.length + 1 <= maxChars) {
      lines[lines.length - 1] = `${current} ${word}`;
    } else {
      lines.push(word);
    }
    return lines;
  }, []);
}

export function QuestionGraph({ graph }: { graph: QuestionGraphData }) {
  const clipId = `plot-${useId().replace(/[^a-zA-Z0-9_-]/g, '')}`;
  const { kind, series = [], bars = [], y_domain: yDomain } = graph;
  const isPlane = kind === 'function';
  const isBar = kind === 'bar';

  const dataX = [...new Set(series.flatMap((s) => s.points.map(([x]) => x)))].sort((a, b) => a - b);
  const xDomain: Domain =
    graph.x_domain ?? (dataX.length > 1 ? [dataX[0], dataX[dataX.length - 1]] : [0, 10]);

  // A backend could send an empty or reversed range: drawing it divides by zero, and the tick
  // loop would never end (the step comes out as 0). Draw nothing instead.
  if (!isUsableDomain(xDomain) || !isUsableDomain(yDomain)) return null;

  const yTicks = makeTicks(yDomain, graph.y_step);
  const yTickWidth = Math.max(0, ...yTicks.values.map((v) => formatTick(v).length)) * CHAR_WIDTH;
  const left = Math.max(48, yTickWidth + 36);
  const right = WIDTH - 24;
  const top = 24;

  const slot = (right - left) / Math.max(1, bars.length);
  const barLabels = bars.map((bar) => wrapLabel(bar.label, Math.floor(slot / CHAR_WIDTH)));
  const extraLines = Math.max(0, ...barLabels.map((lines) => lines.length - 1));
  const bottom = HEIGHT - 48;
  const height = HEIGHT + extraLines * 14;

  // Data coordinates to SVG coordinates. SVG y grows downwards, so y is flipped.
  const sx = (x: number) => left + ((x - xDomain[0]) / (xDomain[1] - xDomain[0])) * (right - left);
  const sy = (y: number) => bottom - ((y - yDomain[0]) / (yDomain[1] - yDomain[0])) * (bottom - top);

  // The coordinate plane puts its axes at zero (or the nearest edge); data graphs use the edges.
  const axisX = isPlane ? sx(clamp(0, xDomain)) : left;
  const axisY = isPlane ? sy(clamp(0, yDomain)) : bottom;
  const hasOrigin = isPlane && within(0, xDomain) && within(0, yDomain);

  const xTicks = isBar ? { step: 1, values: [] } : makeTicks(xDomain, graph.x_step);
  // A line graph is ticked at its data points unless a step is given.
  const xFromData = kind === 'line' && !graph.x_step && dataX.length > 0;
  const xGrid = xFromData ? dataX.filter((x) => within(x, xDomain)) : xTicks.values;
  const xLabels = xFromData
    ? nonOverlapping(xGrid, sx)
    : labelledTicks(xTicks, (right - left) / (xDomain[1] - xDomain[0]), (v) => formatTick(v).length * CHAR_WIDTH);
  const yLabels = labelledTicks(yTicks, (bottom - top) / (yDomain[1] - yDomain[0]), () => FONT_SIZE);

  const toPath = (points: Point[]) => points.map(([x, y]) => `${sx(x)},${sy(y)}`).join(' ');
  const visible = ([x, y]: Point) => within(x, xDomain) && within(y, yDomain);

  const seriesLabels: { text: string; x: number; y: number }[] = [];
  if (!isBar && kind !== 'scatter' && series.length > 1) {
    for (const { label, points } of series) {
      const end = lastVisiblePoint(points, xDomain, yDomain);
      if (!label || !end) continue;
      const x = sx(end[0]) - 6;
      let y = Math.max(top + 12, sy(end[1]) - 8);
      // Push down labels that would sit on top of an earlier one.
      while (seriesLabels.some((o) => Math.abs(o.x - x) < 60 && Math.abs(o.y - y) < 14)) y += 14;
      seriesLabels.push({ text: label, x, y });
    }
  }

  // On the plane, axis titles that only repeat the "x" and "y" end labels are redundant.
  const xTitle = isPlane && graph.x_label === 'x' ? '' : graph.x_label;
  const yTitle = isPlane && graph.y_label === 'y' ? '' : graph.y_label;

  return (
    <figure className="mx-auto w-full max-w-[560px]">
      {graph.title && (
        <p className="mb-1 text-center text-sm font-semibold text-gray-900">{graph.title}</p>
      )}
      <svg
        viewBox={`0 0 ${WIDTH} ${height}`}
        width="100%"
        role="img"
        aria-label={graph.description}
        // The <title> would show the description as a hover tooltip, and it can give answers away.
        style={{ pointerEvents: 'none' }}
        fontSize={FONT_SIZE}
        fill={INK}
      >
        <title>{graph.description}</title>
        <defs>
          <clipPath id={clipId}>
            <rect x={left} y={top} width={right - left} height={bottom - top} />
          </clipPath>
        </defs>

        <g stroke={GRID_COLOR} strokeWidth={1}>
          {yTicks.values.map((v) => (
            <line key={`y${v}`} x1={left} x2={right} y1={sy(v)} y2={sy(v)} />
          ))}
          {xGrid.map((v) => (
            <line key={`x${v}`} x1={sx(v)} x2={sx(v)} y1={top} y2={bottom} />
          ))}
        </g>

        <g stroke={INK} strokeWidth={1.5}>
          <line x1={left} x2={right} y1={axisY} y2={axisY} />
          <line x1={axisX} x2={axisX} y1={top} y2={bottom} />
        </g>

        <g {...HALO}>
          {xLabels
            .filter((v) => !(hasOrigin && v === 0))
            .map((v) => (
              <text key={`x${v}`} x={sx(v)} y={axisY + 16} textAnchor="middle">
                {formatTick(v)}
              </text>
            ))}
          {yLabels
            .filter((v) => !(hasOrigin && v === 0))
            .map((v) => (
              <text key={`y${v}`} x={axisX - 6} y={sy(v) + 4} textAnchor="end">
                {formatTick(v)}
              </text>
            ))}
          {hasOrigin && (
            <text x={axisX - 6} y={axisY + 16} textAnchor="end">
              O
            </text>
          )}
          {isPlane && (
            <g fontStyle="italic" fontSize={14}>
              <text x={right + 8} y={axisY + 4}>
                x
              </text>
              <text x={axisX} y={top - 8} textAnchor="middle">
                y
              </text>
            </g>
          )}
        </g>

        {isBar ? (
          bars.map((bar, i) => {
            const center = left + slot * (i + 0.5);
            const base = sy(clamp(0, yDomain));
            const end = sy(clamp(bar.value, yDomain));
            const width = Math.min(64, slot * 0.6);
            return (
              <g key={i}>
                <rect
                  x={center - width / 2}
                  y={Math.min(base, end)}
                  width={width}
                  height={Math.abs(base - end)}
                  fill={LINE_COLOR}
                />
                <text x={center} y={Math.min(base, end) - 5} textAnchor="middle" {...HALO}>
                  {formatTick(bar.value)}
                </text>
                <text x={center} y={bottom + 16} textAnchor="middle">
                  {barLabels[i].map((line, j) => (
                    <tspan key={j} x={center} dy={j === 0 ? 0 : 14}>
                      {line}
                    </tspan>
                  ))}
                </text>
              </g>
            );
          })
        ) : kind === 'scatter' ? (
          <g>
            {graph.best_fit && (
              <line
                x1={sx(xDomain[0])}
                y1={sy(graph.best_fit.slope * xDomain[0] + graph.best_fit.intercept)}
                x2={sx(xDomain[1])}
                y2={sy(graph.best_fit.slope * xDomain[1] + graph.best_fit.intercept)}
                stroke={INK}
                strokeWidth={2}
                strokeDasharray="7 5"
                clipPath={`url(#${clipId})`}
              />
            )}
            {series[0]?.points.filter(visible).map(([x, y], i) => (
              <circle key={i} cx={sx(x)} cy={sy(y)} r={4} fill={LINE_COLOR} />
            ))}
          </g>
        ) : (
          <g>
            {series.map((s, i) => (
              <g key={i}>
                <polyline
                  points={toPath(s.points)}
                  fill="none"
                  stroke={LINE_COLOR}
                  strokeWidth={2.5}
                  strokeLinejoin="round"
                  strokeLinecap="round"
                  clipPath={`url(#${clipId})`}
                />
                {kind === 'line' &&
                  s.points
                    .filter(visible)
                    .map(([x, y], j) => <circle key={j} cx={sx(x)} cy={sy(y)} r={4} fill={LINE_COLOR} />)}
              </g>
            ))}
          </g>
        )}

        {seriesLabels.map((label, i) => (
          <text key={i} x={label.x} y={label.y} textAnchor="end" fontWeight={600} {...HALO}>
            {label.text}
          </text>
        ))}

        <g fontSize={13}>
          {xTitle && (
            <text x={(left + right) / 2} y={height - 10} textAnchor="middle">
              {xTitle}
            </text>
          )}
          {yTitle && (
            // Rotated about its own anchor so it reads bottom to top.
            <text
              transform={`translate(14 ${(top + bottom) / 2}) rotate(-90)`}
              textAnchor="middle"
            >
              {yTitle}
            </text>
          )}
        </g>
      </svg>
      {/* No visible caption: descriptions list the plotted values, which would give answers away.
          Screen readers still get it as the image's label. */}
    </figure>
  );
}
