import {
  ArrowDownRight,
  ArrowUpRight,
  BookOpen,
  CalendarDays,
  ChartColumn,
  ChevronDown,
  CircleHelp,
  Clock3,
  Radar,
  TrendingDown,
  TrendingUp,
  MoveRight,
  ShieldCheck,
  Layers3,
  ListChecks,
  Database,
} from "lucide-react";
import Nav from "./Nav";
import SignalStatus, { SignalClock } from "./SignalStatus";
import { PriceChart, PerformanceChart } from "./Charts";
import { num, pct, stateColor } from "./format";
import latest from "../public/data/gold_research_latest.json";
import prices from "../public/data/gold_price_series.json";
import backtest from "../public/data/gold_backtest.json";
import ledger from "../public/data/gold_forward_v2.json";

const {
  risk,
  forwardHoldoutMetrics: forward,
  liveExecutionMetrics: metrics,
  dataQuality,
  priceStatus,
} = latest;
const intraday = priceStatus.intraday as { date: string; price: number } | null;
const observed = new Intl.DateTimeFormat("sv-SE", {
  timeZone: "Asia/Shanghai",
  year: "numeric",
  month: "2-digit",
  day: "2-digit",
  hour: "2-digit",
  minute: "2-digit",
  hourCycle: "h23",
}).format(new Date(priceStatus.observedAt));
const previous = prices.at(-2)!.close;
const change = latest.price - previous;
const tapes = prices.slice(-120);
const states = ["牛市", "熊市", "震荡", "恐慌"];

function GoldBanner() {
  const Movement = change < 0 ? ArrowDownRight : change > 0 ? ArrowUpRight : MoveRight;
  const Trend =
    latest.marketStateCode === "s1" ? TrendingUp : latest.marketStateCode === "s3" ? MoveRight : TrendingDown;
  return (
    <section className="banner" aria-label="黄金行情">
      <svg className="contours" viewBox="0 0 1200 220" preserveAspectRatio="none" aria-hidden="true">
        {Array.from({ length: 30 }, (_, i) => (
          <path
            key={i}
            d={`M-20 ${185 + i * 4} C300 ${245 + i * 5} 390 ${215 - i * 5} 635 ${130 + i * 3} S825 ${20 + i * 5} 1020 ${10 + i * 8}`}
          />
        ))}
      </svg>
      <div className="instrument">
        <div className="instrumentHead">
          <h1>COMEX 黄金</h1>
          <span className="symbol">GC</span>
          <span className="asOf">
            <CalendarDays size={14} />
            {latest.asOf} 收盘
          </span>
        </div>
        <div className="quote">
          <strong>{num(latest.price)}</strong>
          <span>美元 / 盎司</span>
        </div>
        <div className="priceMeta">
          <div className={change < 0 ? "negative" : change > 0 ? "positive" : ""}>
            <Movement size={20} />
            {change > 0 ? "+" : ""}
            {num(change)}
            <span>{pct(latest.dailyChange, 2, true)}</span>
          </div>
          <span>
            前收盘 <b>{num(previous)}</b>
          </span>
        </div>
      </div>
      <div className="bannerStats">
        <div>
          <p>
            市场状态 <span>HMM</span>
          </p>
          <strong className={stateColor(latest.marketStateCode)}>
            <Trend size={21} />
            {latest.marketState}
          </strong>
        </div>
        {intraday && (
          <div>
            <p>
              盘中参考 <span>{intraday.date.slice(5)}</span>
            </p>
            <strong title="盘中价仅供参考，不参与收盘信号和回测">{num(intraday.price)}</strong>
          </div>
        )}
      </div>
    </section>
  );
}

function StateTape() {
  return (
    <section className="history" aria-label="HMM 市场状态时间轴">
      <div className="sectionHead">
        <h3>
          市场状态 <small>近 120 个交易日</small>
        </h3>
        <div className="stateKey">
          {states.map((s, i) => (
            <span key={s}>
              <i className={stateColor("s" + (i + 1))} />
              {s}
            </span>
          ))}
        </div>
      </div>
      <div className="stateTape">
        {tapes.map((p) => (
          <span
            key={p.date}
            className={"stateBlock " + stateColor(p.stateCode)}
            title={p.date + " · " + p.state}
          />
        ))}
      </div>
      <div className="tapeAxis">
        <span>{tapes[0].date}</span>
        <span>{latest.asOf}</span>
      </div>
    </section>
  );
}

function Backtest() {
  const start = backtest[0].date;
  const end = backtest.at(-1)!.date;
  return (
    <section id="backtest" className="panel backtest">
      <div className="sectionHead">
        <h2>
          <ChartColumn />
          历史回测<span className="tag">开发期</span>
        </h2>
        <span className="meta">
          <CalendarDays size={15} />
          {start} 至 {end}
        </span>
      </div>
      <dl className="stats">
        <div>
          <dt>策略累计收益</dt>
          <dd className="accent">{pct(metrics.total_return, 2, true)}</dd>
        </div>
        <div>
          <dt>买入持有收益</dt>
          <dd>{pct(metrics.benchmark_return, 2, true)}</dd>
        </div>
        <div>
          <dt>策略年化收益</dt>
          <dd>{pct(metrics.annual_return, 2, true)}</dd>
        </div>
        <div>
          <dt>最大回撤</dt>
          <dd className="negative">{pct(metrics.max_drawdown)}</dd>
        </div>
        <div>
          <dt>夏普比率</dt>
          <dd>{num(metrics.sharpe)}</dd>
        </div>
      </dl>
      <PerformanceChart
        data={backtest.map(({ date, equity, benchmark_equity, drawdown }) => ({
          date,
          equity,
          benchmark_equity,
          drawdown,
        }))}
      />
      <div className="chartNote">
        <span>
          {backtest.length} 个交易日 · 换手 {metrics.test_trades} 日 · 策略买卖各计 {risk.realistic_cost_bps}{" "}
          bps，黄金基准未扣费
        </span>
      </div>
      <details>
        <summary>
          分年度表现 <ChevronDown />
        </summary>
        <div className="tableWrap">
          <table>
            <thead>
              <tr>
                <th>年份</th>
                <th>策略收益</th>
                <th>黄金基准</th>
                <th>最大回撤</th>
                <th>夏普比率</th>
              </tr>
            </thead>
            <tbody>
              {latest.backtestYearly.map((row) => (
                <tr key={row.year}>
                  <td>{row.year}</td>
                  <td data-label="策略收益">{pct(row.total_return, 2, true)}</td>
                  <td data-label="黄金基准">{pct(row.benchmark_return, 2, true)}</td>
                  <td data-label="最大回撤">{pct(row.max_drawdown)}</td>
                  <td data-label="夏普比率">{num(row.sharpe)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p>首尾年份仅统计回测覆盖的交易日，持仓跨年延续。该区间已用于策略选择。</p>
      </details>
    </section>
  );
}

type RecordRow = {
  date: string;
  marketState: string;
  backfilled: boolean;
  state: { guide: string; position: number; equity: number; strategy_ret: number };
};

function Forward() {
  const rows = (ledger.records as RecordRow[]).slice(-5).reverse();
  return (
    <section id="forward" className="panel forward">
      <div className="sectionHead">
        <h2>
          <Radar />
          前瞻模拟<span className="tag">V1</span>
        </h2>
        <span className="meta">
          <Clock3 size={15} />
          {forward.start} 起 · {forward.days} 个交易日
        </span>
      </div>
      <dl className="stats">
        <div>
          <dt>策略累计收益</dt>
          <dd>{forward.days ? pct(forward.total_return, 2, true) : "待积累"}</dd>
        </div>
        <div>
          <dt>黄金基准收益</dt>
          <dd>{forward.days ? pct(forward.benchmark_return, 2, true) : "待积累"}</dd>
        </div>
        <div>
          <dt>换手天数</dt>
          <dd>
            {forward.trade_days} <small>日</small>
          </dd>
        </div>
        <div>
          <dt>延迟补录</dt>
          <dd>
            {forward.backfilled_days} <small>日</small>
          </dd>
        </div>
        <div>
          <dt>错过信号</dt>
          <dd>
            {forward.missed_signals} <small>次</small>
          </dd>
        </div>
      </dl>
      {rows.length > 0 && (
        <div className="tableWrap">
          <table>
            <thead>
              <tr>
                <th>最近交易日</th>
                <th>市场状态</th>
                <th>模拟信号</th>
                <th>收盘仓位</th>
                <th>当日收益</th>
                <th>账户净值</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((row) => (
                <tr key={row.date}>
                  <td>
                    {row.date}
                    {row.backfilled && <span className="flag">补录</span>}
                  </td>
                  <td data-label="市场状态">{row.marketState}</td>
                  <td data-label="模拟信号">{row.state.guide}</td>
                  <td data-label="收盘仓位">{pct(row.state.position, 1)}</td>
                  <td data-label="当日收益">{pct(row.state.strategy_ret, 2, true)}</td>
                  <td data-label="账户净值">{num(row.state.equity, 4)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <p className="note">
        前瞻账户从空仓独立开始，初始净值为 1。每天收盘确认后记录，错过开盘的订单不追溯成交。
      </p>
    </section>
  );
}

function Method() {
  return (
    <section id="method" className="panel method">
      <div className="sectionHead">
        <h2>
          <BookOpen />
          策略说明
        </h2>
        <span className="meta">V1 · 只做多或空仓</span>
      </div>
      <details open>
        <summary>
          <Layers3 />
          趋势与入场条件
          <ChevronDown />
        </summary>
        <p>
          收盘价高于 120 日均线，或 20、60、120 日均线呈多头排列时，策略用 CUSUM
          检测累计价格波动。触发阈值为波动率的 {risk.cusum_threshold_mult} 倍，事件至少间隔{" "}
          {risk.meta_event_gap_days} 个交易日。
        </p>
        <p>
          入场按 {risk.stop_atr_multiple} 倍 ATR 的止损距离和双边费用计算仓位，常态风险预算为{" "}
          {pct(risk.normal_trend_risk_budget, 0)}。当收盘价高于 120 日均线且近 120 日收益达到{" "}
          {pct(risk.strong_trend_ret_120_threshold, 0)} 时，风险预算提高到{" "}
          {pct(risk.strong_trend_risk_budget, 0)}。
        </p>
      </details>
      <details>
        <summary>
          <ListChecks />
          模拟成交与退出
          <ChevronDown />
        </summary>
        <p>
          使用确认收盘数据生成信号，按下一交易日同一开盘价计算仓位并模拟成交。盘中价格仅供参考。实际成交价格可能有偏差。
        </p>
        <p>
          止盈位为入场价加 {risk.profit_atr_multiple} 倍 ATR，止损位为入场价减 {risk.stop_atr_multiple} 倍
          ATR。HMM 模型连续 {risk.hmm_exit_confirmation_days} 个交易日判定为熊市或恐慌，且每天收盘价低于 60
          日均线时，也会触发退出。
        </p>
      </details>
      <details>
        <summary>
          <ShieldCheck />
          仓位与风险限制
          <ChevronDown />
        </summary>
        <p>
          仓位上限 {pct(risk.max_position, 0)}，最大杠杆 {num(risk.max_leverage, 1)} 倍。回撤达到{" "}
          {pct(risk.max_drawdown_soft, 0)} 时目标仓位减半，达到 {pct(risk.max_drawdown_hard, 0)} 时清仓，冷却{" "}
          {risk.hard_drawdown_cooldown_days} 个交易日。跳空可能使实际损失超出止损预算。
        </p>
      </details>
      <details>
        <summary>
          <Database />
          数据来源与更新
          <ChevronDown />
        </summary>
        <p>
          {latest.assetDetail} 利率采用前一可得的三个月期美国国债收益率 DGS3MO，扣减{" "}
          {risk.cash_yield_haircut_bps} 个基点后给闲置现金计息，下限为零。
        </p>
        <p>
          确认交易日 {latest.asOf} · 网站更新 {observed}（北京时间） · 利率观测日 {dataQuality.lastYieldDate}{" "}
          · 已隔离 {dataQuality.quarantinedHistoricalOpens.length} 个异常开盘价。
        </p>
      </details>
    </section>
  );
}

export default function Home() {
  return (
    <SignalClock>
      <Nav observed={observed} />
      <main id="overview" className="container">
        <GoldBanner />
        <div className="overviewGrid">
          <section className="panel market">
            <PriceChart
              data={prices.map(({ date, close, sma_5, sma_20, sma_60, sma_120 }) => ({
                date,
                close,
                sma_5,
                sma_20,
                sma_60,
                sma_120,
              }))}
            />
            <StateTape />
          </section>
          <SignalStatus />
        </div>
        <Backtest />
        <Forward />
        <Method />
        <footer>
          <CircleHelp size={17} />
          <div>
            <b>仅用于研究复盘，不构成投资建议。</b>{" "}
            本站展示历史回测和模拟信号，未连接交易账户。黄金使用连续合约代理数据，未模拟真实换月、整数手数和保证金。历史表现不保证未来收益。
          </div>
          <a href="#overview">返回顶部 ↑</a>
        </footer>
      </main>
    </SignalClock>
  );
}
