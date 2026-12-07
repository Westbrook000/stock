const test = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");

const source = fs.readFileSync(require.resolve("../../caisen/static/app.js"), "utf8");
const internalFn = source.match(/^function isInternalEvidence\(item\)\{[^\n]*\}/m)?.[0];
const labelFn = source.match(/^function evidenceLabel\(item\)\{[^\n]*\}/m)?.[0];
const patternNameFn = source.match(/^function patternName\(pattern\)\{[^\n]*\}/m)?.[0];
const isMainBottomFn = source.match(/^function isMainBottom\(pattern\)\{[^\n]*\}/m)?.[0];
const namesDecl = source.match(/^const names=\{[^\n]*\};/m)?.[0];
const legacyNamesDecl = source.match(/^const legacyNames=\{[^\n]*\};/m)?.[0];
assert.ok(internalFn && labelFn && patternNameFn && isMainBottomFn && namesDecl && legacyNamesDecl, "production evidence and name formatters are available");
const context = vm.createContext({ fmt: (value, digits = 2) => Number(value).toFixed(digits) });
vm.runInContext(`${namesDecl}\n${legacyNamesDecl}\n${isMainBottomFn}\n${patternNameFn}\n${internalFn}\n${labelFn}\nglobalThis.api={isInternalEvidence,evidenceLabel,patternName};`, context);
const { isInternalEvidence, evidenceLabel, patternName } = context.api;

test("pattern quality evidence is concise, Chinese, and uses observed dates before confirmation", () => {
  const mature = evidenceLabel({ code: "structure_duration", value: {
    start_date: "2025-01-01", observed_date: "2025-05-01", duration_days: 120,
    first_valid_break_date: "2025-05-01", eligible: true
  }});
  assert.match(mature, /结构起点 2025-01-01 → 首次突破 2025-05-01/);
  assert.match(mature, /持续 120 天 · 超过3自然月/);

  const pending = evidenceLabel({ code: "structure_duration", value: {
    start_date: "2025-01-01", observed_date: "2025-04-15", duration_days: 104,
    first_valid_break_date: null, eligible: true
  }});
  assert.match(pending, /观察日 2025-04-15/);
  assert.match(pending, /尚未突破/);
  assert.doesNotMatch(pending, /首次突破 2025-04-15/);
});

test("low-position and drawdown evidence explain percentiles, thresholds, and passing branch", () => {
  const position = evidenceLabel({ code: "low_position", value: {
    position_ratio: 0.25, position_pass: true, drawdown_pass: false, passed: true
  }});
  assert.match(position, /区间位置 25\.0%（门槛≤30%）/);
  assert.match(position, /通过分支：历史价格低位/);

  const drawdown = evidenceLabel({ code: "prepattern_drawdown", value: {
    high: 100, drawdown: 0.35, threshold: 0.30, passed: true
  }});
  assert.match(drawdown, /前高 100\.00 · 回撤 35\.0%（门槛≥30\.0%，通过）/);
  assert.equal(evidenceLabel({ code: "pattern_quality_pass", value: true }), "形态质量门槛：通过");
  assert.equal(evidenceLabel({ code: "first_valid_break", value: "2025-05-01" }), "首次有效突破：2025-05-01");
});

test("bullish triangle_top and V8 evidence render Chinese labels", () => {
  assert.equal(patternName({ pattern_type: "triangle_top", direction: "bullish" }), "收敛三角形");
  assert.equal(patternName({ pattern_type: "triangle_top", direction: "bearish" }), "收敛三角形头部");

  const flagEv = evidenceLabel({
    code: "flag_geometry",
    value: { version: "v2", pole_bars: 12, pole_gain_pct: 0.2, pole_er: 0.85, flag_bars: 8, correction_ratio: 0.35, channel_width_ratio: 0.14 }
  });
  assert.match(flagEv, /旗形通道 V2/);
  assert.match(flagEv, /ER 0\.85/);

  const triEv = evidenceLabel({
    code: "triangle_geometry",
    value: { version: "v8", rally_bars: 15, rally_gain_pct: 0.24, rally_er: 0.8, wedge_bars: 16, convergence_at_frozen: 0.62, base_width: 1.6 }
  });
  assert.match(triEv, /收敛三角形 V8/);
  assert.match(triEv, /收敛度 62\.0%/);
});

test("internal position-history caches are filtered instead of rendered", () => {
  assert.equal(isInternalEvidence({ code: "position_history_cache", value: { _position_history: true, dates: [1, 2] } }), true);
  assert.equal(isInternalEvidence({ code: "quality_evidence", value: { _cache: [1, 2] } }), true);
});
