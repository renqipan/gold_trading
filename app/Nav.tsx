"use client";

import { useContext, useEffect, useRef, useState } from "react";
import { Download, Moon, Sun, FileDown } from "lucide-react";

import { Freshness } from "./SignalStatus";

const links = [
  ["overview", "市场概览"],
  ["backtest", "历史回测"],
  ["forward", "前瞻模拟"],
  ["method", "策略说明"],
];
const datasets = [
  ["黄金日线", "gold_price_series"],
  ["历史回测", "gold_backtest"],
  ["前瞻账本", "gold_forward_v2"],
  ["最新策略摘要", "gold_research_latest"],
];

export default function Nav({ observed }: { observed: string }) {
  const fresh = useContext(Freshness);
  const [current, setCurrent] = useState("overview");
  const [open, setOpen] = useState(false);
  const menu = useRef<HTMLDivElement>(null);
  const trigger = useRef<HTMLButtonElement>(null);

  useEffect(() => {
    const sections = links.map(([id]) => document.getElementById(id)!);
    const update = () => {
      const atBottom = window.scrollY + window.innerHeight >= document.documentElement.scrollHeight - 2;
      const section = sections.filter((s) => s.getBoundingClientRect().top <= 155).at(-1);
      const target = sections.find((s) => "#" + s.id === window.location.hash);
      const bottomSection = target && target.getBoundingClientRect().top > 0 ? target.id : "method";
      setCurrent(atBottom ? bottomSection : (section?.id ?? "overview"));
    };
    update();
    window.addEventListener("scroll", update, { passive: true });
    window.addEventListener("resize", update);
    window.addEventListener("hashchange", update);
    return () => {
      window.removeEventListener("scroll", update);
      window.removeEventListener("resize", update);
      window.removeEventListener("hashchange", update);
    };
  }, []);

  useEffect(() => {
    if (!open) return;
    function outside(e: Event) {
      if (!menu.current?.contains(e.target as Node)) setOpen(false);
    }
    function escape(e: KeyboardEvent) {
      if (e.key === "Escape") {
        setOpen(false);
        trigger.current?.focus();
      }
    }
    document.addEventListener("pointerdown", outside);
    document.addEventListener("focusin", outside);
    document.addEventListener("keydown", escape);
    return () => {
      document.removeEventListener("pointerdown", outside);
      document.removeEventListener("focusin", outside);
      document.removeEventListener("keydown", escape);
    };
  }, [open]);

  function switchTheme() {
    const root = document.documentElement;
    root.dataset.theme = root.dataset.theme === "dark" ? "light" : "dark";
    try {
      localStorage.setItem("gold-theme", root.dataset.theme);
    } catch {
      /* Private browsing */
    }
  }

  return (
    <header className="siteHeader">
      <div className="container headerInner">
        <a className="brand" href="#overview">
          <span aria-hidden="true" />
          黄金交易研究站
        </a>
        <nav aria-label="页面导航">
          {links.map(([id, label]) => (
            <a key={id} href={"#" + id} aria-current={current === id ? "location" : undefined}>
              {label}
            </a>
          ))}
        </nav>
        <div className="utilities">
          <span className="update" title={"网站更新于 " + observed + "（北京时间）"}>
            <span className={"dot " + (fresh ? "valid" : "")} />
            {fresh === false ? (
              "等待更新"
            ) : (
              <span>
                <span className="updateDate">更新于 {observed.slice(5, 10)} </span>
                {observed.slice(-5)}
              </span>
            )}
          </span>
          <button
            type="button"
            aria-label="切换明暗主题"
            title="切换明暗主题"
            className="iconButton theme"
            onClick={switchTheme}
          >
            <Moon size={19} />
            <Sun size={20} />
          </button>
          <div ref={menu} className="download">
            <button
              type="button"
              className="iconButton"
              title="下载数据"
              aria-label="下载数据"
              aria-expanded={open}
              aria-controls="files"
              onClick={() => setOpen(!open)}
              ref={trigger}
            >
              <Download size={19} />
            </button>
            <div id="files" className="fileList" hidden={!open}>
              <strong>下载数据 · JSON</strong>
              {datasets.map(([title, path]) => (
                <a key={path} download href={"/data/" + path + ".json"} onClick={() => setOpen(false)}>
                  {title}
                  <FileDown size={16} />
                </a>
              ))}
            </div>
          </div>
        </div>
      </div>
    </header>
  );
}
