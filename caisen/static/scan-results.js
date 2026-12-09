(function (root) {
  function buildQuery({page = 1, action = "", patternTypes = []} = {}) {
    const query = new URLSearchParams({page: String(page), sort: "rank", order: "asc"});
    if (action) query.set("action", action);
    if (patternTypes.length) query.set("pattern_types", patternTypes.join(","));
    return query.toString();
  }

  function historyPatterns(row, options) {
    const relevant = row.action === "WATCH" ? (row.watch || []).map(item => item.pattern_id)
      : row.action === "CONSIDER_BUY" ? [row.selected_plan?.pattern_id].filter(Boolean) : [];
    const ended = new Set(["invalidated", "expired", "target_reached", "followthrough_confirmed"]);
    const timeframes = options?.timeframes?.length ? options.timeframes : ["1d", "1w"];
    const patternTypes = options?.patternTypes || [];
    if (options) {
      return timeframes.flatMap(timeframe => {
        const types = patternTypes.length ? patternTypes : [...new Set((row.patterns || [])
          .filter(item => item.timeframe === timeframe).map(item => item.pattern_type))];
        return types.map(patternType => {
        const matches = (row.patterns || []).filter(item => item.timeframe === timeframe
          && item.pattern_type === patternType && !ended.has(item.state));
        const triggered = matches.find(item => relevant.includes(item.pattern_id));
        const primary = matches.filter(item => !item.parent_id && !item.execution_suppressed);
        return triggered || primary.sort((a, b) =>
          (b.confirmation_date || b.formed_at || "").localeCompare(a.confirmation_date || a.formed_at || ""))[0] || null;
        }).filter(Boolean);
      })
        .filter((item, index, all) => all.findIndex(other =>
          (other.pattern_id || `${other.timeframe}:${other.pattern_type}`) ===
          (item.pattern_id || `${item.timeframe}:${item.pattern_type}`)) === index);
    }
    return ["1d", "1w"].flatMap(timeframe => {
      const matches = (row.patterns || []).filter(item => item.timeframe === timeframe && !ended.has(item.state));
      if (row.summary_version === 2) return matches[0] ? [matches[0]] : [];
      const triggered = matches.find(item => relevant.includes(item.pattern_id));
      const primary = matches.filter(item => !item.parent_id && !item.execution_suppressed);
      const main = primary.filter(item => item.selected_main || item.is_main_structure);
      const latest = (main.length ? main : primary).reduce((best, item) =>
        !best || (item.confirmation_date || item.formed_at || "") >
          (best.confirmation_date || best.formed_at || "") ? item : best, null);
      return triggered || latest ? [triggered || latest] : [];
    });
  }

  function breakoutStatus(pattern) {
    const attempt = pattern?.breakout_attempt;
    if (!attempt || !attempt.state || attempt.state === "none") return "";
    const price = Number.isFinite(Number(attempt.required_close))
      ? Number(attempt.required_close).toFixed(3) : "—";
    if (attempt.state === "waiting_confirmation")
      return `待确认 · 首次越界 ${attempt.started_at || "日期未记录"} · 冻结确认价 ${price}`;
    if (attempt.state === "confirmed")
      return `已确认 · ${attempt.confirmed_at || "日期未记录"} · 冻结确认价 ${price}`;
    const labels = {cancelled:"尝试已取消", invalidated:"结构已失效", expired:"尝试已到期"};
    return labels[attempt.state] || "";
  }

  function thumbnailPattern(row, patternTypes = [], timeframe = "") {
    const matches = (row.patterns || []).filter(pattern =>
      (!patternTypes.length || patternTypes.includes(pattern.pattern_type)) &&
      (!timeframe || pattern.timeframe === timeframe));
    const preferred = matches.find(pattern => pattern.decision_pattern);
    return preferred || matches[0];
  }
  function decodeMiniCandles(encoded) {
    if (!encoded) return [];
    try {
      const bytes = atob(encoded);
      if (bytes.length > 96 || bytes.length % 4) return [];
      return Array.from({length: bytes.length / 4}, (_, index) => {
        const start = index * 4;
        return {open:bytes.charCodeAt(start), close:bytes.charCodeAt(start+1),
                low:bytes.charCodeAt(start+2), high:bytes.charCodeAt(start+3)};
      });
    } catch { return []; }
  }

  root.CaisenScanResults = {buildQuery, historyPatterns, breakoutStatus, thumbnailPattern, decodeMiniCandles};
  if (typeof module !== "undefined" && module.exports) module.exports = root.CaisenScanResults;
})(typeof window === "undefined" ? globalThis : window);
