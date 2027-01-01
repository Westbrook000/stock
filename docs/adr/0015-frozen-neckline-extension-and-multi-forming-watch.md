# Remove Post-Freeze Slope Re-Checks, Export Deduplicated Forming Watch Candidates, and Adopt F5 Ranking

We stop re-checking slope and cumulative change while a **Frozen Neckline** extends past its latest **Independent Touch** (governing extension validity via the 180-day age cap and `[0.15, 0.60]` relative height guardrail without invalidating on dips below the formation-period low), fix `export_forming_patterns()` so `waiting` (**Pending Breakout Confirmation Watch**) candidates are no longer skipped, export deduplicated forming candidates (projected price gap `> 0.5 ATR` or shared touches `< 50%`, max 5 per symbol/timeframe while keeping all WATCH-eligible candidates), and rank `pure_neckline_bottom` candidates with `F5`: yearly **Formation Span** tier → **Independent Touch** count → `abs(min(0.0, annualized_slope)) + 0.5 * max_gap_ratio` → raw high-tip residual.

## Considered Options

- **Keep extension-period cumulative `[-35%, +8%]` check**: Rejected because bases whose slope sits near `-35%` at freeze time disappear after a few extra trading days or calendar/trading-day jitter even when price stays valid.
- **Invalidate a Frozen Neckline when price dips below the formation-period low**: Rejected because V-shaped washout-and-breakout bottoms never create a new `2 ATR` resistance pivot on the way up; overly deep washouts are already filtered out by `rel_height <= 0.60` using live `base_low`.
- **Keep single-candidate forming export or export all unfiltered candidates**: Rejected because exporting only candidate `#1` lets a far-away line shadow near-term `<= 2 ATR` or `waiting` candidates, whereas naked full export floods DetailPage with overlapping lines.
- **Keep `F1` (`-n, 2|s|+gap`) or adopt `F3` (`-n, -span//180, |s|+0.5g`)**: Rejected after a 6,595-trade empirical comparison showed `F5` (`-span//365, -n, |s|+0.5g`) delivered the strongest Top-25% expectancy and separation (`Win 39.6% / AvgR +0.664 / PF 2.07`, `+0.452R` Top−Bot spread vs `+0.145R` for `F1` and `+0.328R` for `F3`), aligning with Caisen's bottom-scale principle while retaining `max_touch_gap_ratio` as a third-tier tie-breaker.

## Consequences

- **Frozen Necklines** no longer flicker or vanish during post-freeze extension waiting for a **Buffered Breakout**.
- Market scan lists and **Intraday Alert Pool** recommendations remain one primary item per symbol (`waiting` > `<= 2 ATR` > `F5` score) while surfacing previously shadowed near-term WATCH and `waiting` opportunities.
- DetailPage renders the primary candidate on the main chart by default and folds secondary deduplicated forming candidates into a collapsible `"其他候选颈线（N）"` section for manual inspection.
