"use client";

import { useId, useMemo, useRef, useState } from "react";
import { ChartNoAxesCombined, Maximize2, X } from "lucide-react";
import { num, pct } from "./format";

type Quote = { date: string; close: number; sma_5: number; sma_20: number; sma_60: number; sma_120: number };
type Account = { date: string; equity: number; benchmark_equity: number; drawdown: number };
type Series = { label: string; color: string; values: number[] };
const movingAverages = [
  { key: "sma_5", label: "MA5", color: "var(--ma5)" },
  { key: "sma_20", label: "MA20", color: "var(--ma20)" },
  { key: "sma_60", label: "MA60", color: "var(--ma60)" },
  { key: "sma_120", label: "MA120", color: "var(--ma120)" },
] as const;

function geometry(lines: Series[], percent: boolean) {
  let min = Infinity,
    max = -Infinity;
  for (const { values } of lines) {
    min = Math.min(min, ...values);
    max = Math.max(max, ...values);
  }
  const spread = max - min || Math.abs(max) * 0.01 || 1;
  const scale = 10 ** Math.floor(Math.log10(spread / 5));
  const step = scale * ([1, 1.5, 2, 2.5, 3, 4, 5, 7.5, 10].find((n) => n * scale >= spread / 5) ?? 10);
  const low = min - spread * 0.065;
  const high = max === 0 ? 0 : max + spread * 0.065;
  const topTick = Math.floor(high / step);
  const ticks = Array.from({ length: topTick - Math.ceil(low / step) + 1 }, (_, i) => (topTick - i) * step);
  const y = (v: number) => (high - v) / (high - low);
  const paths = lines.map((line) =>
    line.values
      .map(
        (v, i, arr) =>
          (i ? "L" : "M") + ((i * 1000) / (arr.length - 1)).toFixed(2) + " " + (300 * y(v)).toFixed(2),
      )
      .join(" "),
  );
  return { ticks, paths, y, baseline: percent ? y(0) * 300 : 300 };
}

function Plot({
  dates,
  lines,
  label,
  percent = false,
}: {
  dates: string[];
  lines: Series[];
  label: string;
  percent?: boolean;
}) {
  const gradient = useId();
  const [cursor, setCursor] = useState<number | null>(null);
  const { ticks, paths, y, baseline } = useMemo(() => geometry(lines, percent), [lines, percent]);
  const last = dates.length - 1;
  const active = cursor === null ? null : Math.min(cursor, last);
  const x = (i: number) => (i / last) * 100 + "%";
  const top = (v: number) => y(v) * 100 + "%";
  const format = (v: number, digits = 2) => (percent ? pct(v, digits) : num(v, digits));
  const end = lines[0].values[last];
  const fullYear = dates[0].slice(0, 4) !== dates[last].slice(0, 4) && dates.length > 200;
  const dateFormat = (date: string) => (fullYear ? date.slice(0, 7).replace("-", ".") : date.slice(5));
  function inspect(e: React.PointerEvent<HTMLDivElement>) {
    const rect = e.currentTarget.getBoundingClientRect();
    setCursor(Math.max(0, Math.min(last, Math.round(((e.clientX - rect.left) / rect.width) * last))));
  }
  const readout =
    active === null
      ? ""
      : dates[active] + " " + lines.map((l) => l.label + format(l.values[active])).join("，");

  return (
    <div className="plotFrame">
      <div
        className="plot"
        tabIndex={0}
        role="slider"
        aria-label={label + "，使用左右方向键查看每日数据"}
        aria-valuemin={0}
        aria-valuemax={last}
        aria-valuenow={active ?? last}
        aria-valuetext={readout || dates[last] + " " + format(end)}
        onKeyDown={(e) => {
          if (e.key === "Escape") setCursor(null);
          if (!["ArrowLeft", "ArrowRight", "Home", "End"].includes(e.key)) return;
          e.preventDefault();
          setCursor(
            e.key === "Home"
              ? 0
              : e.key === "End"
                ? last
                : Math.min(last, Math.max(0, (active ?? last) + (e.key === "ArrowLeft" ? -1 : 1))),
          );
        }}
        onBlur={() => setCursor(null)}
        onPointerLeave={(e) => {
          if (e.pointerType !== "touch") setCursor(null);
        }}
        onPointerCancel={() => setCursor(null)}
        onPointerMove={inspect}
        onPointerDown={inspect}
      >
        {ticks.map((tick, i) => (
          <div key={i} className="plotGrid" style={{ top: top(tick) }}>
            {(percent || Math.abs(y(tick) - y(end)) > 0.095) && <span>{format(tick, 0)}</span>}
          </div>
        ))}
        <svg
          role="img"
          aria-label={label}
          className="lines"
          viewBox="0 0 1000 300"
          preserveAspectRatio="none"
        >
          <defs>
            <linearGradient
              id={gradient}
              x1="0"
              x2="0"
              y1={baseline === 0 ? "1" : "0"}
              y2={baseline === 0 ? "0" : "1"}
            >
              <stop stopColor={lines[0].color} stopOpacity="0.22" />
              <stop offset="1" stopColor={lines[0].color} stopOpacity="0.015" />
            </linearGradient>
          </defs>
          <path d={paths[0] + " L1000 " + baseline + " H0 Z"} fill={`url(#${gradient})`} />
          {lines
            .map((line, i) => (
              <path
                key={line.label}
                className="trace"
                data-line={line.label}
                d={paths[i]}
                stroke={line.color}
                strokeWidth={i ? 1.6 : 2.4}
                fill="none"
                vectorEffect="non-scaling-stroke"
              />
            ))
            .reverse()}
        </svg>
        {!percent && (
          <div className="lastLine" style={{ top: top(end) }}>
            <span>{format(end)}</span>
            <i />
          </div>
        )}
        <div className="plotDates">
          {Array.from({ length: 7 }, (_, i) => {
            const at = Math.round((last * i) / 6);
            return (
              <span key={i} style={{ left: x(at) }}>
                {dateFormat(dates[at])}
              </span>
            );
          })}
        </div>
        {active !== null && (
          <>
            <div className="crosshair" style={{ left: x(active) }}>
              {lines.map((l) => (
                <i key={l.label} style={{ top: top(l.values[active]), background: l.color }} />
              ))}
            </div>
            <div
              className="plotTip"
              style={{
                [active > last / 2 ? "right" : "left"]:
                  `calc(${x(active > last / 2 ? last - active : active)} + 12px)`,
              }}
            >
              <b>{dates[active]}</b>
              {lines.map((l) => (
                <div key={l.label}>
                  <i style={{ background: l.color }} />
                  {l.label}
                  <strong>{format(l.values[active])}</strong>
                </div>
              ))}
            </div>
          </>
        )}
      </div>
    </div>
  );
}

export function PriceChart({ data }: { data: Quote[] }) {
  const dialog = useRef<HTMLDialogElement>(null);
  const [days, setDays] = useState(360);
  const [hidden, setHidden] = useState<string[]>([]);
  const recent = data.slice(-days);
  const series: Series[] = [
    { label: "收盘价", color: "var(--price)", values: recent.map((p) => p.close) },
    ...movingAverages
      .filter((m) => !hidden.includes(m.key))
      .map((m) => ({
        ...m,
        values: recent.map((p) => p[m.key]),
      })),
  ];
  const [expanded, setExpanded] = useState(false);
  function contents(full: boolean) {
    return (
      <>
        <div className="sectionHead chartHead">
          <h2>
            <ChartNoAxesCombined />
            黄金价格走势
          </h2>
          <div className="chartTools">
            <div className="segments" role="group" aria-label="展示交易日数">
              {[30, 90, 180, 360, data.length].map((n) => (
                <button
                  key={n}
                  className="period"
                  type="button"
                  aria-pressed={days === n}
                  onClick={() => setDays(n)}
                >
                  {n === data.length ? "全部" : n + "日"}
                </button>
              ))}
            </div>
            <button
              type="button"
              className="iconButton expand"
              title={full ? "关闭大图" : "放大图表"}
              aria-label={full ? "关闭大图" : "放大图表"}
              onClick={() => {
                if (full) dialog.current?.close();
                else {
                  setExpanded(true);
                  dialog.current?.showModal();
                }
              }}
            >
              {full ? <X size={20} /> : <Maximize2 size={16} />}
            </button>
          </div>
        </div>
        <div className="legend" aria-label="价格与移动均线">
          <span>
            <i style={{ background: "var(--price)" }} />
            收盘价
          </span>
          {movingAverages.map((m) => (
            <button
              key={m.key}
              type="button"
              aria-pressed={!hidden.includes(m.key)}
              title={"切换 " + m.label.slice(2) + " 日均线"}
              onClick={() =>
                setHidden((prev) =>
                  prev.includes(m.key) ? prev.filter((key) => key !== m.key) : [...prev, m.key],
                )
              }
            >
              <i style={{ background: m.color }} />
              {m.label}
            </button>
          ))}
        </div>
        <Plot key={days} label="黄金价格走势图" lines={series} dates={recent.map((p) => p.date)} />
      </>
    );
  }
  return (
    <>
      {contents(false)}
      <dialog ref={dialog} aria-label="黄金价格走势大图" onClose={() => setExpanded(false)}>
        {expanded && contents(true)}
      </dialog>
    </>
  );
}

export function PerformanceChart({ data }: { data: Account[] }) {
  const [loss, setLoss] = useState(false);
  let peak = 1;
  const strategy = {
    label: "V1 策略",
    color: loss ? "var(--down)" : "var(--price)",
    values: data.map((row) => (loss ? row.drawdown : row.equity - 1)),
  };
  const benchmark = {
    label: "买入持有",
    color: "var(--ma20)",
    values: data.map((row) => {
      peak = Math.max(peak, row.benchmark_equity);
      return row.benchmark_equity / (loss ? peak : 1) - 1;
    }),
  };
  return (
    <div className="performance">
      <div className="sectionHead">
        <div className="legend">
          <span>
            <i style={{ background: strategy.color }} />
            V1 策略
          </span>
          <span>
            <i style={{ background: benchmark.color }} />
            买入持有
          </span>
        </div>
        <div className="segments" role="group" aria-label="回测图表指标">
          <button type="button" aria-pressed={!loss} onClick={() => setLoss(false)}>
            累计收益
          </button>
          <button type="button" aria-pressed={loss} onClick={() => setLoss(true)}>
            回撤
          </button>
        </div>
      </div>
      <Plot
        dates={data.map((d) => d.date)}
        percent
        lines={[strategy, benchmark]}
        label={loss ? "回测回撤曲线" : "回测累计收益曲线"}
      />
    </div>
  );
}
