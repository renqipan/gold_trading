# V1 策略网站更新规则

1. 仅本地重建可用 npm run update:data。离线研究使用 npm run update:data -- --offline，只写入 local_logs/offline_v2。
2. 日常发布仅在用户要求发布或已授权定时任务中执行 ./scripts/update_website_daily.sh。需干净的 main，脚本会同步、验证、提交和推送。
3. 自动发布仅允许 gold_research_latest.json、gold_price_series.json、gold_backtest.json、gold_forward_v2.json 四个公开文件。gold_forward_ledger.json 为旧版封存账本。
4. 新确认日线必须在交易日历收盘后至少 10 分钟重新取得，盘中价仅供展示。缺日、异常行情、输入版本漂移或历史变化时停止。不得删除账本以重试。
5. 日更只复核固定主区间的版本排名，不调整参数、不自动切换策略。文件校验值、逐日净值、风险配置、版本排名或账本不符均停止发布。前瞻从冻结输入重放并逐行校验，错过的信号不按过去开盘追溯成交。
6. 推送后若需确认部署状态，另查托管平台。完整规则见 README.md 和 research/STRATEGY_SELECTION.md。
