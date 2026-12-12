import { createHash } from "node:crypto";
import { readFileSync } from "node:fs";

const directory = process.argv[2] ?? "public/data";
function readJson(path, hashes) {
  const bytes = readFileSync(directory + "/" + path);
  if (hashes) assertEqual(path + " SHA-256", createHash("sha256").update(bytes).digest("hex"), hashes[path]);
  return JSON.parse(bytes.toString("utf8"));
}

function assertClose(name, actual, expected, tolerance = 1e-9) {
  if (!Number.isFinite(actual) || !Number.isFinite(expected) || Math.abs(actual - expected) > tolerance) {
    throw new Error(`${name} mismatch: actual=${actual}, expected=${expected}`);
  }
}

function assertEqual(name, actual, expected) {
  if (actual !== expected) {
    throw new Error(`${name} mismatch: actual=${actual}, expected=${expected}`);
  }
}

function assertTrue(name, condition) {
  if (!condition) throw new Error(`${name} failed`);
}

function assertStrictlyIncreasingDates(name, rows) {
  let previous = "";
  const seen = new Set();
  for (const row of rows) {
    if (typeof row.date !== "string" || !/^\d{4}-\d{2}-\d{2}$/.test(row.date)) {
      throw new Error(`${name} has an invalid date: ${row.date}`);
    }
    if (seen.has(row.date) || (previous && row.date <= previous)) {
      throw new Error(`${name} dates must be unique and strictly increasing: ${row.date}`);
    }
    seen.add(row.date);
    previous = row.date;
  }
}

const latest = readJson("gold_research_latest.json");
const hashes = latest.dataQuality?.fileSha256;
assertTrue("data file hashes", !!hashes);
const prices = readJson("gold_price_series.json", hashes);
const backtest = readJson("gold_backtest.json", hashes);
const forwardLedger = readJson("gold_forward_v2.json", hashes);
const shanghaiToday = new Date().toLocaleDateString("sv-SE", { timeZone: "Asia/Shanghai" });
function confirmationTime(date, end) {
  const close = Date.parse(end);
  assertTrue("valid GC close", Number.isFinite(close) && new Date(close).toISOString().slice(0, 10) === date
    && new Date(close).getUTCHours() >= 16);
  return close + 10 * 60000;
}

if (!prices.length) throw new Error("gold_price_series.json is empty");
if (!backtest.length) throw new Error("gold_backtest.json is empty");
assertEqual("price window", prices.length, 900);
assertEqual("development length", backtest.length, 977);
assertEqual("development start", backtest[0].date, "2023-02-28");
assertEqual("development end", backtest.at(-1).date, "2026-12-11");
assertEqual("forward start", forwardLedger.start, "2026-12-14");
assertEqual("forward sample start", latest.forwardHoldoutMetrics.start, forwardLedger.start);
assertEqual("seed identity", latest.dataQuality.seedSha256, forwardLedger.seedSha256);
assertStrictlyIncreasingDates("gold_price_series.json", prices);
assertStrictlyIncreasingDates("gold_backtest.json", backtest);
assertStrictlyIncreasingDates("gold_forward_v2.json records", forwardLedger.records || []);
let peak = 1;
let worst = 0;
for (const row of backtest) {
  for (const field of ["equity", "benchmark_equity"]) {
    assertTrue("positive " + field, Number.isFinite(row[field]) && row[field] > 0);
  }
  assertTrue("valid development position", Number.isFinite(row.position) && row.position >= 0 && row.position <= 1);
  peak = Math.max(peak, row.equity);
  assertClose("daily drawdown", row.drawdown, row.equity / peak - 1);
  worst = Math.min(worst, row.drawdown);
}
assertClose("maximum drawdown", latest.liveExecutionMetrics.max_drawdown, worst);
assertClose("annual return", latest.liveExecutionMetrics.annual_return, backtest.at(-1).equity ** (252 / backtest.length) - 1);
assertEqual("net cost", latest.liveExecutionMetrics.cost_bps, 8);
assertEqual("simulation cost", latest.risk.realistic_cost_bps, 8);
const history = [...backtest, ...forwardLedger.records].slice(-prices.length);
for (const [index, row] of prices.entries()) {
  const record = history[index];
  assertEqual("chart date", row.date, record.date);
  assertClose("chart position", row.position, (record.state ?? record).position);
  if (record.input) assertClose("forward close", row.close, record.input.gold_close);
  for (const field of ["close", "sma_5", "sma_20", "sma_60", "sma_120"]) {
    if (!Number.isFinite(row[field]) || row[field] <= 0) {
      throw new Error(`${field} is missing in the visible chart window: ${row.date}`);
    }
  }
  if (typeof row.state !== "string" || typeof row.stateCode !== "string") {
    throw new Error(`HMM state is missing in the visible chart window: ${row.date}`);
  }
}
if (!latest.liveExecutionMetrics || !Number.isFinite(latest.liveExecutionMetrics.total_return)) {
  throw new Error("latest.liveExecutionMetrics is missing");
}
if (!latest.priceStatus || typeof latest.priceStatus.isFinal !== "boolean") {
  throw new Error("latest.priceStatus is missing");
}
assertEqual("latest.priceStatus.sessionDate", latest.priceStatus.sessionDate, latest.asOf);
assertEqual("latest.priceStatus.timezone", latest.priceStatus.timezone, "Asia/Shanghai");
assertEqual("schemaVersion", latest.schemaVersion, 2);
assertEqual("confirmed", latest.priceStatus.isFinal, true);
assertEqual("verified", latest.priceStatus.verified, true);
assertEqual("strategy", latest.strategy, "V1");
assertEqual("engine", forwardLedger.executionEngineVersion, "v1-next-open-net-risk");
assertEqual("performance engine", latest.liveExecutionMetrics.execution_model, forwardLedger.executionEngineVersion);
const fetched = Date.parse(latest.priceStatus.fetchedAt);
const observed = Date.parse(latest.priceStatus.observedAt);
const confirmedAt = confirmationTime(latest.asOf, latest.priceStatus.barEnd);
const due = Date.parse(latest.dataQuality.nextConfirmationDue);
assertTrue("post-close successful fetch", fetched >= confirmedAt && observed >= fetched && observed <= Date.now());
assertTrue("recheck actual market age", Date.now() < due && due <= confirmedAt + 7 * 86400000);
const yieldAge = (Date.parse(shanghaiToday) - Date.parse(latest.dataQuality.lastYieldDate)) / 86400000;
assertTrue("Treasury freshness", yieldAge >= 0 && yieldAge <= 10);
assertEqual("last confirmed date", latest.dataQuality.lastConfirmed, latest.asOf);
if (latest.asOf > shanghaiToday) {
  throw new Error(`latest.asOf cannot be in the future: ${latest.asOf}`);
}
if (!Number.isFinite(Date.parse(latest.priceStatus.observedAt))) {
  throw new Error("latest.priceStatus.observedAt is invalid");
}
for (const field of ["ablation", "entryModeComparison", "modelMetrics", "modelValidation"]) {
  if (field in latest) throw new Error(`retired research field must not be published: ${field}`);
}
if (typeof latest.isMetaEvent !== "boolean" || typeof latest.isAcceptedEvent !== "boolean") {
  throw new Error("latest meta-event flags are missing");
}
if (latest.risk.long_only !== true || latest.risk.max_position > 1 || latest.risk.max_leverage > 1) {
  throw new Error("formal strategy must remain long-only and unlevered");
}
if (!Array.isArray(latest.dataQuality?.staleWarnings)) {
  throw new Error("raw data staleness audit is missing");
}
if (latest.dataQuality?.passed !== true) {
  throw new Error("site release is blocked because the data-quality gate did not pass");
}
if (latest.dataQuality?.assetIdentity?.passed !== true) {
  throw new Error("site release is blocked because the gold asset identity is not verified");
}
assertEqual("latest.asset", latest.asset, "COMEX 黄金连续合约 QO00Y/GC proxy");
const goldSource = String(latest.dataQuality.assetIdentity.source || "");
if (/Au99\.99|Shanghai Gold Exchange/i.test(goldSource)) {
  throw new Error(`site release is blocked because a different gold asset was substituted: ${goldSource}`);
}
if (latest.risk.cash_yield_enabled !== true || latest.risk.cash_yield_haircut_bps < 0) {
  throw new Error("cash-yield policy is missing or invalid");
}
if (latest.backtestRobustness?.sample_role !== "reviewed_development_history_not_independent_out_of_sample") {
  throw new Error("backtest sample role is missing or misleading");
}
const eightBpsStress = latest.backtestRobustness.cost_stress?.find((row) => row.cost_bps === 8);
if (!eightBpsStress) throw new Error("8bps cost stress is missing");
assertClose("8bps stress return", eightBpsStress.total_return, latest.liveExecutionMetrics.total_return);
if (forwardLedger.appendOnly !== true || !Array.isArray(forwardLedger.records)) {
  throw new Error("append-only forward ledger is missing or invalid");
}
assertEqual("forward strategy version", latest.forwardHoldoutMetrics.strategy_version, forwardLedger.strategyVersion);
assertEqual(
  "forward config fingerprint",
  latest.forwardHoldoutMetrics.config_fingerprint,
  forwardLedger.configFingerprint,
);
assertEqual("forward record count", latest.forwardHoldoutMetrics.days, forwardLedger.records.length);

assertEqual("missed signals", latest.forwardHoldoutMetrics.missed_signals,
  forwardLedger.records.filter(r => r.state.missed_signal).length);
assertEqual("trade days", latest.forwardHoldoutMetrics.trade_days,
  forwardLedger.records.filter(r => r.state.turnover > 0).length);
assertEqual("late days", latest.forwardHoldoutMetrics.backfilled_days,
  forwardLedger.records.filter(r => r.backfilled).length);
let prior;
let wealth = 1;
let benchmark = 1;
for (const record of forwardLedger.records) {
  const state = record.state;
  assertTrue("confirmed inputs", record.date >= forwardLedger.start && record.date <= latest.asOf
    && Date.parse(record.fetchedAt) >= confirmationTime(record.date, record.barEnd)
    && Date.parse(record.decisionAt) >= Date.parse(record.fetchedAt)
    && Date.parse(record.decisionAt) <= observed);
  const input = record.input;
  assertTrue("valid forward OHLC", [input.gold_close,input.gold_open,input.gold_high,input.gold_low].every(
    x => Number.isFinite(x) && x > 0 && x >= input.gold_low && x <= input.gold_high));
  assertClose("forward daily benchmark", state.benchmark_ret,
    prior ? input.gold_close / prior.input.gold_close - 1 : 0);
  assertEqual("backfill flag", record.backfilled, !state.decision_timely);
  assertTrue("exclusive orders", !(state.pending_entry && state.pending_exit));
  if (state.pending_entry || state.pending_exit) {
    assertTrue("timely order", state.decision_timely && !state.missed_signal && state.order_date > record.date);
    assertEqual("decision precedes order", state.order_at, record.decisionAt);
    assertTrue("opening still available", Date.parse(state.order_at) < Date.parse(state.order_open_at));
  }
  if (state.entry_fill_price !== null) {
    assertTrue("scheduled entry", prior?.state.pending_entry && !!state.filled_open_at);
    assertClose("opening fill", state.entry_fill_price, input.gold_open);
  }
  if (state.filled_open_at) {
    assertEqual("prior order target", prior?.state.order_date, record.date);
    assertEqual("prior order decision", prior?.state.order_at, state.filled_order_at);
    assertEqual("prior order time", prior?.state.order_open_at, record.marketOpen);
    assertTrue("order before fill", Date.parse(state.filled_order_at) < Date.parse(state.filled_open_at));
    assertEqual("opening timestamp", state.filled_open_at, record.marketOpen);
  }
  wealth *= 1 + state.strategy_ret;
  benchmark *= 1 + state.benchmark_ret;
  assertTrue("long-only state", Number.isFinite(state.cash) && Number.isFinite(state.units)
    && state.cash >= 0 && state.units >= 0 && wealth > 0);
  assertClose("inventory weight", state.position, state.units * input.gold_close / wealth);
  prior = record;
  assertClose("cash plus inventory", wealth, state.cash + state.units * record.input.gold_close);
  assertClose("frozen equity", wealth, state.equity);
  assertClose("benchmark equity", benchmark, state.benchmark_equity);
}
assertClose("forward return", latest.forwardHoldoutMetrics.total_return, wealth - 1);
assertClose("forward benchmark", latest.forwardHoldoutMetrics.benchmark_return, benchmark - 1);
assertEqual("forward end", latest.forwardHoldoutMetrics.end, forwardLedger.records.at(-1)?.date ?? null);
if (latest.asOf >= forwardLedger.start) {
  assertEqual("forward coverage", forwardLedger.records.at(-1)?.date, latest.asOf);
  const lastState = forwardLedger.records.at(-1).state;
  assertClose("forward position", lastState.position, latest.position);
  assertEqual("forward order date", lastState.order_date, latest.orderDate);
  assertEqual("forward order time", lastState.order_open_at, latest.orderOpenAt);
}
const lastPrice = prices.at(-1);
const previousPrice = prices.at(-2);
const lastBacktest = backtest.at(-1);

assertEqual("latest.asOf", latest.asOf, lastPrice.date);
assertClose("latest.price", latest.price, lastPrice.close);
assertClose("confirmed price", latest.price, latest.dataQuality.latestFrozenClose);
assertEqual("guide", latest.guide, lastPrice.guide);
assertEqual("state", latest.marketState, lastPrice.state);
assertClose("latest.position", latest.position, lastPrice.position);
assertClose("latest.recommendedPosition", latest.recommendedPosition, lastPrice.recommendedPosition);
assertEqual("latest.pendingReduce", latest.pendingReduce, lastPrice.pendingReduce);
assertEqual("latest.pendingEntry", latest.pendingEntry, lastPrice.pendingEntry);
assertEqual("latest.pendingExit", latest.pendingExit, lastPrice.pendingExit);
assertEqual("latest.riskHalted", latest.riskHalted, lastPrice.riskHalted);
assertEqual("latest.atrStop", latest.atrStop, lastPrice.atrStop);
assertEqual("latest.takeProfit", latest.takeProfit, lastPrice.takeProfit);

const hasPosition = latest.position > 1e-12;
const orders = [latest.pendingEntry, latest.pendingExit, latest.pendingReduce].filter(Boolean).length;
assertTrue("mutually exclusive pending order", orders <= 1);
assertTrue("dated order", orders ? latest.orderDate > latest.asOf : latest.orderDate === null);
if (latest.pendingEntry) {
  assertClose("pending-entry position", latest.position, 0);
  assertTrue("pending-entry target must be positive", latest.recommendedPosition > 0);
  assertTrue("pending-entry guide", String(latest.guide).startsWith("买入"));
  assertEqual("pending-entry rawSignal", latest.rawSignal, "long_pending");
} else if (latest.pendingExit) {
  assertTrue("pending-exit position must still be held", hasPosition);
  assertClose("pending-exit target", latest.recommendedPosition, 0);
  assertTrue("pending-exit guide", String(latest.guide).startsWith("卖出"));
  assertEqual("pending-exit rawSignal", latest.rawSignal, "flat_pending");
} else if (latest.pendingReduce) {
  assertTrue("reduction with inventory", hasPosition && latest.recommendedPosition > 0);
  assertEqual("reduction signal", latest.rawSignal, "reduce_pending");
} else if (hasPosition && !latest.riskHalted) {
  assertEqual("held-position guide", latest.guide, "持有");
  assertEqual("held-position rawSignal", latest.rawSignal, "long");
  assertClose("held-position target", latest.recommendedPosition, latest.position);
} else if (latest.riskHalted) {
  assertTrue("risk-halted guide", String(latest.guide).startsWith("回撤冷却"));
  assertEqual("risk-halted rawSignal", latest.rawSignal, "risk_halted");
  if (!hasPosition) assertClose("risk-halted target", latest.recommendedPosition, 0);
} else {
  const flatGuideToRawSignal = { "卖出/空仓": "flat", "持有/观望": "hold" };
  assertTrue("flat guide", Object.hasOwn(flatGuideToRawSignal, latest.guide));
  assertEqual("flat rawSignal", latest.rawSignal, flatGuideToRawSignal[latest.guide]);
  assertClose("flat target", latest.recommendedPosition, 0);
}

if (hasPosition) {
  assertTrue("held position requires finite stop", Number.isFinite(latest.atrStop));
  assertTrue("held position requires finite take-profit", Number.isFinite(latest.takeProfit));
  assertTrue("stop must be below current price", latest.atrStop < latest.price);
  assertTrue("take-profit must be above current price", latest.takeProfit > latest.price);
  assertTrue("held position requires entry date", /^\d{4}-\d{2}-\d{2}$/.test(latest.entryDate));
  assertTrue("entry date cannot be after asOf", latest.entryDate <= latest.asOf);
  assertTrue("held position requires finite entry fill price", Number.isFinite(latest.entryFillPrice));
  assertTrue("held position requires finite entry cost price", Number.isFinite(latest.entryCostPrice));
  assertTrue("entry prices must be positive", latest.entryFillPrice > 0 && latest.entryCostPrice > 0);
  assertTrue(
    "held position requires valid entry target position",
    Number.isFinite(latest.entryTargetPosition)
      && latest.entryTargetPosition >= 0
      && latest.entryTargetPosition <= 1,
  );
  assertClose(
    "entryCostPrice includes buy-side transaction cost",
    latest.entryCostPrice,
    latest.entryFillPrice * (1 + latest.risk.realistic_cost_bps / 10000),
  );
} else {
  assertEqual("flat stop", latest.atrStop, null);
  assertEqual("flat take-profit", latest.takeProfit, null);
  assertEqual("flat entryDate", latest.entryDate, null);
  assertEqual("flat entryFillPrice", latest.entryFillPrice, null);
  assertEqual("flat entryCostPrice", latest.entryCostPrice, null);
  assertEqual("flat entryTargetPosition", latest.entryTargetPosition, null);
}

if (previousPrice) {
  assertClose("latest.dailyChange", latest.dailyChange, lastPrice.close / previousPrice.close - 1);
}

assertClose("8bps backtest total_return", latest.liveExecutionMetrics.total_return, lastBacktest.equity - 1);
assertClose("backtest benchmark_return", latest.backtestMetrics.benchmark_return, lastBacktest.benchmark_equity - 1);
assertClose("live benchmark_return", latest.liveExecutionMetrics.benchmark_return, lastBacktest.benchmark_equity - 1);
console.log(
  `site data ok: asOf=${latest.asOf}, price=${latest.price}, strategy8bps=${latest.liveExecutionMetrics.total_return}, benchmark=${latest.backtestMetrics.benchmark_return}`,
);
