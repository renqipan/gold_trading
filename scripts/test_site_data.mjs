// Exercise the release checks on private copies, after the clean bundle has passed.
import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import { cpSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { spawnSync } from "node:child_process";

const dir = mkdtempSync(join(tmpdir(), "gold-snapshot-"));
function reject(file, change, rehash, expected) {
  const read = (name) => JSON.parse(readFileSync(join("public/data", name), "utf8"));
  const manifest = "gold_research_latest.json";
  const latest = read(manifest);
  const payload = read(file);
  change(payload);
  const bytes = JSON.stringify(payload);
  writeFileSync(join(dir, file), bytes);
  if (rehash) latest.dataQuality.fileSha256[file] = createHash("sha256").update(bytes).digest("hex");
  writeFileSync(join(dir, manifest), JSON.stringify(latest));
  const result = spawnSync(process.execPath, ["scripts/check-site-data.mjs", dir], { encoding: "utf8" });
  assert.equal(result.status, 1);
  assert.match(result.stderr, expected);
}

try {
  cpSync("public/data", dir, { recursive: true });
  const file = "gold_backtest.json";
  reject(file, rows => { rows[200].equity = -1; }, false, /SHA-256 mismatch/);
  reject(file, rows => { rows[200].equity = -1; }, true, /positive equity failed/);
  reject(file, rows => { rows[200].drawdown = -1; }, true, /daily drawdown mismatch/);
  reject(file, rows => { rows[200].position = 1.1; }, true, /valid development position failed/);
  console.log("4 inconsistent snapshot checks passed");
} finally {
  rmSync(dir, { recursive: true, force: true });
}
