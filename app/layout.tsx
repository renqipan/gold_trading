import type { Metadata } from "next";
import "@fontsource-variable/inter";
import "./globals.css";

export const metadata: Metadata = {
  title: "黄金交易研究站",
  icons: { icon: "/mark.svg" },
  description: "查看 COMEX 黄金收盘行情、趋势与 HMM 市场状态，跟踪 V1 策略的历史回测和独立前瞻模拟。",
};

export default function RootLayout({ children }: { children: React.ReactNode }) {
  return (
    <html lang="zh-CN" suppressHydrationWarning>
      <body>
        <script
          dangerouslySetInnerHTML={{
            __html:
              'try { if (localStorage.getItem("gold-theme") === "dark") document.documentElement.dataset.theme = "dark" } catch {}',
          }}
        />
        {children}
      </body>
    </html>
  );
}
