"use client";

import { createContext, useContext, useEffect, useState } from "react";
import { Activity, ArrowUpRight, Clock3, ShieldCheck } from "lucide-react";
import latest from "../public/data/gold_research_latest.json";
import { num, pct } from "./format";

const { risk, priceStatus, dataQuality, forwardHoldoutMetrics: forward } = latest;
const deadline = Date.parse(latest.orderOpenAt ?? dataQuality.nextConfirmationDue);

// The dial has three categories. It is not a confidence score.
function SignalDial({ direction }: { direction: number | null }) {
  const colors = ["var(--down)", "var(--gold)", "var(--up)"];
  return (
    <svg className="dial" viewBox="0 0 260 140" aria-hidden="true">
      {colors.map((color, i) => (
        <g
          key={color}
          transform={`rotate(${i * 60} 130 126)`}
          stroke={direction === null ? "var(--line)" : color}
        >
          <path
            d="M 20 126 A 110 110 0 0 1 75 30.737"
            pathLength="100"
            fill="none"
            strokeWidth="12"
            strokeDasharray="96 4"
            strokeDashoffset="-2"
            opacity={direction === null || direction === i ? 1 : 0.45}
          />
          {Array.from({ length: 10 }, (_, j) => (
            <path
              key={j}
              d="M 33 126 h 6"
              transform={`rotate(${j * 6 + 3} 130 126)`}
              strokeWidth="1.4"
              stroke="var(--tick)"
            />
          ))}
        </g>
      ))}
      {direction !== null && (
        <g transform={`rotate(${30 + direction * 60} 130 126)`}>
          <circle
            cx="20"
            cy="126"
            r="10.5"
            fill="var(--panel)"
            stroke={colors[direction]}
            strokeWidth="2.5"
          />
          <circle cx="20" cy="126" r="5.5" fill={colors[direction]} />
        </g>
      )}
    </svg>
  );
}

export const Freshness = createContext<boolean | null>(null);

export function SignalClock({ children }: { children: React.ReactNode }) {
  const [fresh, setFresh] = useState<boolean | null>(null);
  useEffect(() => {
    const check = () => setFresh(priceStatus.verified && dataQuality.passed && Date.now() < deadline);
    check();
    const timer = window.setInterval(check, 30000);
    document.addEventListener("visibilitychange", check);
    return () => {
      clearInterval(timer);
      document.removeEventListener("visibilitychange", check);
    };
  }, []);
  return <Freshness.Provider value={fresh}>{children}</Freshness.Provider>;
}

export default function SignalStatus() {
  const fresh = useContext(Freshness);
  const active = fresh && forward.days > 0;
  const direction = !active
    ? null
    : latest.guide.includes("卖出")
      ? 0
      : latest.guide.includes("买入")
        ? 2
        : 1;
  const caption =
    fresh === null
      ? "核对时效"
      : !fresh
        ? "等待更新"
        : !forward.days
          ? "等待前瞻"
          : latest.guide.split("（")[0];
  const detail =
    fresh === null
      ? "正在核对行情"
      : !fresh
        ? "已过确认时限，仅展示历史快照"
        : !forward.days
          ? "前瞻尚未开始，以下为开发记录"
          : latest.orderDate
            ? `计划于 ${latest.orderDate} 开盘模拟`
            : latest.riskHalted
              ? latest.guide
              : "暂无待执行订单";
  const target = latest.recommendedPosition ?? latest.position;
  const entry = latest.position > 0 && latest.entryCostPrice != null;
  return (
    <section className="panel signal" aria-labelledby="signal-title">
      <div className="sectionHead">
        <h2 id="signal-title">
          <Activity />
          策略信号<span className="tag">V1</span>
        </h2>
        <a className="textLink" href="#method">
          信号规则
          <ArrowUpRight size={15} />
        </a>
      </div>
      <div className="dialSpace">
        <div className="dialWrap">
          <SignalDial direction={direction} />
          <div className="dialReadout" aria-live="polite">
            <strong data-side={direction}>{caption}</strong>
            <span className={active && !latest.orderDate && !latest.riskHalted ? undefined : "longDetail"}>
              {detail}
            </span>
          </div>
        </div>
      </div>
      <dl className="signalData">
        <div>
          <dt>收盘仓位</dt>
          <dd>{pct(latest.position, 1)}</dd>
        </div>
        <div>
          <dt>{active ? "预计仓位" : "快照预计仓位"}</dt>
          <dd>{pct(target, 1)}</dd>
        </div>
        <div>
          <dt>止损价</dt>
          <dd>{latest.atrStop != null ? num(latest.atrStop) : "—"}</dd>
        </div>
        <div>
          <dt>止盈价</dt>
          <dd>{latest.takeProfit != null ? num(latest.takeProfit) : "—"}</dd>
        </div>
      </dl>
      {(!active || latest.orderDate || latest.riskHalted) && <div className="mobileDetail">{detail}</div>}
      {entry && (
        <div className="entry">
          入场日 {latest.entryDate} · 入场目标 {pct(latest.entryTargetPosition ?? 0, 1)}
          <br />
          开盘成交 {num(latest.entryFillPrice!)} · 含费成本 {num(latest.entryCostPrice!)}
        </div>
      )}
      <div className="signalFoot">
        {active ? <ShieldCheck size={16} /> : <Clock3 size={16} />}
        {active ? "收盘确认 · 次日开盘模拟执行" : "仅供研究 · 未连接交易账户"}
      </div>
    </section>
  );
}
