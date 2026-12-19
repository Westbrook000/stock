# Confirmed Structure Exit Floor and Main-Bottom 1 ATR Exit

This intentionally revises the confirmed-pattern exit rules and supersedes the earlier `0.5 ATR` confirmed main-bottom threshold and floorless confirmed `bull_flag` dynamic exit. Confirmed `bull_flag` lifecycle rules are separated from forming candidate rules (the 60-bar limit, 50% retracement, lower-rail break, and rail intersection apply only while forming). Confirmed patterns use `max(Dynamic Structure Exit, Structure Exit Floor)`:

- `bull_flag`: dynamic exit is frozen upper-rail projection minus `max(2 ticks, 1 × previous ATR14)`; the floor is confirmation-day close × `0.85` in market scan/recognition and trade plans, and actual entry fill × `0.92` in fixed backtests.
- `pure_neckline_bottom` / `triangle_bottom`: dynamic exit is frozen-neckline projection minus `1 × previous ATR14`, including historical/batch recomputation; the floor uses the same `0.85` scan and `0.92` backtest rules.
- Fixed backtests add close-triggered, next-open structure exits for main bottoms while keeping the existing 8% intraday protective stop, measured target, and end-of-period liquidation priority.
- Confirmed lifecycle rules apply to every confirmed `bull_flag` snapshot regardless of experiment profile; forming rules and `support_spring` / `triangle_top` exits are unchanged.

## Considered Options

- **Keep the floorless dynamic exit**: Rejected because the threshold can decline indefinitely and leave old confirmed flags active, and because scan/backtest main-bottom exits had no shared floor.
- **Keep the legacy `0.5 ATR` fixed structure exit for non-default profiles**: Rejected because experiment profiles would expose inconsistent post-confirmation behavior; confirmed snapshots must carry one lifecycle rule.
- **Apply the floor to forming candidates too**: Rejected because forming invalidation and expiry rules are intentionally different and out of scope.

## Consequences

- Confirmed `bull_flag` and main-bottom scan invalidation references expose dynamic price, floor, effective threshold, and binding basis; terminal patterns omit the current reference.
- Fixed backtest results change for the three confirmed patterns, requiring a full 1,000-instrument frozen snapshot comparison before release.
- `support_spring`, `triangle_top`, forming candidates, entry timing, the 8% stop fraction, measured-target formulas, and UI watch labels retain their existing rules.
