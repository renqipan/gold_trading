# 黄金交易研究站 · V1 次日开盘策略

本项目模拟只做多、无借款的黄金连续价格敞口，用于量化研究。没有连接经纪商，也没有下单功能。

## 执行规则

- 黄金收盘价高于 MA120，或 MA20 > MA60 > MA120 时允许做多。绝对 CUSUM 事件间隔至少 5 根日线。负向冲击也能触发事件。
- HMM 固定使用 ret_20、vol_20、sma_gap_60、drawdown_120，扩展训练窗约每 252 行重训，单向过滤。最高波动状态沿用“恐慌”名称，不保证对应下跌。
- GC 交易日历显示收盘后等待 10 分钟，再请求对应日线。历史模拟假设能在下一交易日开盘前计算出信号。前瞻按实际决策时间核对，达到或晚于计划开盘才生成的入场或 HMM 卖出信号不追溯成交，累计错过次数单独展示。
- 按下一交易日开盘价和信号日 ATR14 计算模拟数量并按同一开盘价成交。仓位受现金、1 倍名义上限和 6 ATR 止损风险约束。计划止损风险包含买入和按止损价卖出的两笔费用。缺失计划开盘价时取消买单，风险卖单延至下一可用开盘。普通预算 10%，价格高于 MA120 且 120 日收益至少 12% 时预算 14%。预算受 max_single_loss 限制，跳空可使损失超出预算。
- 止盈 10 ATR、止损 6 ATR，基于实际模拟成交开盘及信号日 ATR。跳空按开盘价，日内双触发按止损优先。HMM 熊市或恐慌且连续 20 日跌破 MA60，触发退出。开盘相对风险峰值回撤 18% 时将仓位上限降到初始目标的一半，30% 时模拟清仓并冷却 63 个交易日。冷却结束重设风险峰值，总回撤仍按原峰值统计。
- 现金按上一行可用的 DGS3MO 减 50bp、下限零、按日历天数计息。收益按单边 8bp，Sharpe 扣除相同口径现金收益。价格基准从首日收盘开始，不计费用。最大回撤按收盘净值统计。

## 数据和版本

开发历史冻结至 2026-12-11。主区间按单边 8 个基点复算，计入双边止损费用的 V1 比原 V1 多 0.43 个百分点，比 V2 多 30.70 个百分点。2017 年起连续复算则比原 V1 少 0.22 个百分点。正式模拟采用修正后的 V1。详见 [版本选择](research/STRATEGY_SELECTION.md) 和 [种子说明](research/seeds/README.md)。

| 文件 | 用途 |
|---|---|
| research/confirmed.py | 冻结输入校验、交易日历、收盘证明和新数据拼接 |
| research/execution.py | V2 候选执行模型，仅用于研究 |
| research/gold_research_pipeline.py | 特征、HMM、信号、指标、发布和账本校验。backtest_next_open 执行正式 V1 |
| public/data/gold_forward_ledger.json | V1 封存的 75 条快照，禁止重写 |
| public/data/gold_forward_v2.json | 第二版账本格式，记录恢复后的 V1 独立模拟账户，自 2026-12-14 空仓起步，按确认交易日追加 |
| public/data/gold_research_latest.json | 最新确认状态、单独的盘中参考报价、前瞻与开发指标 |
| public/data/gold_price_series.json | 900 行确认历史，网站展示最近 360 行 |
| public/data/gold_backtest.json | 开发期净值，止于 2026-12-11 |
| scripts/compare_versions.py | 同输入对比原 V1、修正 V1 和候选 V2，只有新版净累计收益严格更高才选新版 |
| scripts/evaluate_v2.py | 固定实验和配对区块重抽，不读前瞻数据 |
| research/contract_ledger.py | 独立的逐合约成交与结算对账工具 |

旧版审计和计划中的价格、规则及路径只适用于对应历史版本。正式策略、输入代码、种子与直接依赖均纳入版本控制。配置或核心代码指纹变化会阻止继续写入，空账本同样校验，需新建独立版本。升级依赖时也需要复测。

## 本地使用

使用 Node.js 20.9+、Python 3.12 和 macOS 或 Linux。已安装依赖的项目升级时也需同步 requirements.txt。

```bash
npm ci
python3.12 -m venv .venv-research
.venv-research/bin/python -m pip install -r research/requirements.txt
npm run test:strategy
npm run update:data -- --offline
npm run compare:versions
npm run research:v2
npm run dev
```

离线重放写入 local_logs/offline_v2，不刷新行情、改写公开文件或追加记录。研究实验在 local_logs/v2_experiments，正式运行日志在 local_logs/production_v2。local_logs 不提交。

- npm run test:sources 主动探测黄金及 FRED 数据，探测失败不会写入网站。
- npm run update:data 联网重建本地四个网站数据文件，未执行 Git 提交。先在临时目录验证，验证成功后逐文件原子替换，捕获写入异常时恢复原件。
- npm run verify 运行执行器测试、网站文件校验、主区间收益排序和逐日净值复算、前瞻重放、TypeScript 检查及构建。历史快照过期时会阻止发布，离线研究仍可运行。
- npm run update:daily 在干净 main 上同步远端、联网重建、验证、提交并推送。只有明确执行发布时才使用此命令。

GitHub Actions 每天安排四次更新。北京时间 02:17、14:17、20:17 各一次，另一次在芝加哥当地时间 16:12（北京时间次日夏令时 05:12、冬令时 06:12）。收盘后更新用于在下一交易日开盘前计算信号。GitHub 高峰期可能延迟触发。盘中只可更新参考价。缺失任何必需的确认交易日、异常 OHLC、行情源失败或账本漂移均阻止写入。FRED 冻结观测在 7 天内复用，超过 7 天尝试刷新，超过 10 天禁止降级。未取得新数据时不将盘中缓存自动转为终值。每次通过验证的更新推送到 main，由 Vercel 的 Git 集成触发生产部署。

## 适用边界

连续代理仍有历史缺日、换月与来源差异。公开净值不是逐合约期货账户收益。精确成交需要逐月行情、分钟报价、成交回执、保证金和移仓记录。历史结果存在样本选择风险，不能保证未来收益。
