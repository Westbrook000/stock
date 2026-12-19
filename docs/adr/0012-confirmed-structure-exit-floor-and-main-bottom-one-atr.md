# Confirmed Structure Exit Rules: Pure Neckline 2.5 ATR, Flag/Triangle Reverted

This decision supersedes the earlier unified `1 ATR + floor` confirmed structure-exit experiment after the prototype and follow-up review. The rules are now shape-specific:

- `pure_neckline_bottom`: confirmed structure exit uses `max(Dynamic Structure Exit, Structure Exit Floor)` where the dynamic exit is frozen-neckline projection minus `2.5 × previous ATR14`. The floor is confirmation-day close × `0.85` in market scan/recognition and trade plans, and actual entry fill × `0.92` (the 8% protective stop level) in fixed backtests. Fixed backtests retain close-triggered next-open structure exits while keeping intraday 8% stop, measured-target, and end-of-period priority.
- `bull_flag`: reverted to the baseline `1741f6224` behavior. Confirmed flags again follow the forming termination rules (60-bar limit, 50% retracement, lower-rail break, rail intersection), and the dynamic structure exit is the floorless frozen upper-rail projection minus `max(2 ticks, 1 × previous ATR14)`. No 0.85/0.92 floor clamp is applied.
- `triangle_bottom`: reverted to the baseline `1741f6224` behavior. Confirmed invalidation uses frozen neckline projection minus `0.5 × previous ATR14` with no floor, the baseline crossing-confirmation logic is used (no waiting-attempt retention), and fixed backtests do not create main-bottom structure exits for triangles.
- `support_spring` and `triangle_top` are unchanged. Entry timing, 8% stop fraction, measured-target formulas, and UI watch labels are unchanged.

## Considered Options

- **Keep the unified 1 ATR + floor rules**: Rejected after the frozen 1,000-account backtest showed material regression from flag lifecycle changes and from the 1 ATR main-bottom threshold.
- **Apply 2.5 ATR + floor to all main bottoms**: Rejected; `triangle_bottom` was explicitly reverted to baseline and the prototype validated 2.5 ATR only for `pure_neckline_bottom`.
- **Keep 2-close confirmation instead of widening ATR**: Rejected; confirmation only reached +749,916 net PnL versus the +1,407,567 improvement at 2.5 ATR in the prototype.

## Consequences

- `pure_neckline_bottom` scan/plan invalidation references expose dynamic price, floor, effective threshold, and binding basis at `2.5 ATR`; `triangle_bottom` and `bull_flag` references match the baseline fields (flag fixed/dynamic baseline reference, triangle 0.5 ATR or fixed reference).
- Scan/recognition and fixed backtests must be re-run on the frozen snapshot before release because `pure_neckline_bottom` recognition invalidation also moves to 2.5 ATR while flag/triangle restore baseline trade sets.
- UI/scan-summary features from tickets 01 and 02 remain; tests for the reverted flag/triangle structure-exit behavior are updated accordingly.
