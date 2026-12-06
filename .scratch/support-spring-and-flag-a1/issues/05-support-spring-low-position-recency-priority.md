# 05: Enforce Support Spring Low-Position, Recency, No-Nesting & Same-Day Priority

**What to build:** Complete the Stage 1 **Support Spring** ruleset by enforcing V6-aligned low-position and touch-recency filters, guaranteeing **Support Spring** is never nested-suppressed by larger bottom patterns, enforcing same-day primary-signal priority, and exposing a named daily research experiment profile with full regression coverage.

**Blocked by:** 04: Build End-to-End Causal Support Spring Tracer Bullet

**Status:** done

- [x] Low-position gating admits a **Support Spring** only when its **Support Floor** sits at `<= 35%` of full-history price range OR when the 2-year drawdown prior to the first **Support Touch** is `>= 40%`.
- [x] No 6-month maturity floor is imposed, while any **Support Floor** whose latest **Support Touch** is older than `180` calendar days at breakdown is rejected.
- [x] Active `pure_neckline_bottom` and `triangle_bottom` structures never apply nested suppression to **Support Spring** candidates, allowing early bottom entries to trigger naturally.
- [x] When multiple buy signals confirm on the same session, primary-signal selection strictly follows `pure_neckline_bottom > triangle_bottom > support_spring > bull_flag`.
- [x] A named experiment profile runs cleanly through daily research CLI with isolated signal caching, and automated prefix-causality, low-position, recency, no-nesting, and same-day priority tests all pass alongside the full test suite.
