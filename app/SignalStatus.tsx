"use client";

import { useEffect, useState } from "react";

export default function SignalStatus({ expires, verified, guide, orderDate, tone, started }: {
  expires: string;
  verified: boolean;
  guide: string;
  orderDate: string | null;
  tone: string;
  started: boolean;
}) {
  const [fresh, setFresh] = useState<boolean | null>(null);
  useEffect(() => {
    const check = () => setFresh(verified && Date.now() < Date.parse(expires));
    check();
    const timer = window.setInterval(check, 30000);
    return () => window.clearInterval(timer);
  }, [expires, verified]);

  const caption = fresh === null ? "核对时效" : !fresh ? "等待更新" :
    !started ? "等待前瞻" : guide.split("（")[0];
  return (
    <>
      <p className="eyebrow">V1 · 收盘模拟信号</p>
      <h1 className={fresh && started ? tone : "watch"}>{caption}</h1>
      <p className="decisionCopy" aria-live="polite">
        {fresh === false ? "等待下一次确认，以下仅为历史快照。" :
          fresh && !started ? "前瞻账户从空仓开始。下方仓位为开发期末记录。" :
          fresh && orderDate ? `计划于 ${orderDate} 开盘按当时价格模拟，未连接交易账户。` :
          fresh ? guide : "正在核对最近一次有效行情。"}
      </p>
    </>
  );
}
