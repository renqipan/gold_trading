export const num = (value: number, digits = 2) =>
  value.toLocaleString("en-US", { minimumFractionDigits: digits, maximumFractionDigits: digits });

export function pct(value: number, digits = 2, signed = false) {
  return (signed && value > 0 ? "+" : "") + (value * 100).toFixed(digits) + "%";
}

export const stateColor = (code: string) =>
  ({ s1: "bull", s2: "bear", s3: "range", s4: "panic" })[code] ?? "range";
