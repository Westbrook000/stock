# Freeze the confirmation price at the first eligible boundary crossing

Status: Proposed. The decisions below are agreed during design. The production behavior is documented in ADR 0002 and the current specifications.

## Agreed decisions

- A first eligible close strictly beyond the known boundary starts a breakout attempt. For Support Spring, the directional crossing is a close back above support after the breakdown qualifies.
- Set the frozen confirmation price to the crossing bar's boundary level plus the buffer derived from the preceding completed bar. Keep each shape's existing ATR multiplier and minimum tick buffer, including the 0.75 ATR multiplier for Support Spring. A strict close above the frozen price confirms the attempt, including on the crossing bar itself.
- If a later close falls below the projection of the boundary associated with the attempt, cancel the attempt. A fresh eligible crossing starts a new attempt with its own frozen price.
- Candidates may be refitted before a crossing or after an attempt ends, except `bull_flag`: its first valid fitted channel remains fixed for the structure's lifecycle. Keep each shape's applicable validity period and use no shared wait limit.
- A triangle's breakout window applies to the first crossing only. An attempt already started inside the window can confirm beyond 75% and expires no later than the apex or an earlier applicable validity limit. A crossing before the window cannot qualify retroactively. A fresh crossing can start an attempt inside the window if the pattern is still valid.
- Keep the descending flag, continuation triangle top and triangle bottom as separate patterns with their own measured target rules. The flag allows approximate parallelism without widening. A buffered channel breakout confirms the flag, while its measured target remains locked until a close strictly exceeds the pole's prior high.

- Check each shape's structural invalidation conditions before confirming or cancelling an attempt. Structural invalidation ends the pattern and forbids a retry on that structure. A close back inside the breakout boundary cancels only the attempt if the structure remains valid. The same distinction applies to early crossings.
- For the first descending-flag research run, require both rails to slope down and the closing width of the fitted segment to be 80%–100% of its opening width. This provisional range admits parallel or mildly convergent flags and excludes widening. Select any production tolerance after replay.
- If multiple shapes confirm for the same instrument on the same bar, keep their evidence and use the existing primary-pattern ranking to choose the single trade target.

## Replay cases for future implementation

- A first crossing immediately clears the frozen threshold and confirms on that bar.
- A first crossing stays inside the buffer, and later ATR moves without changing its confirmation price.
- A close returns inside the boundary and a later crossing freezes a new price. In a separate case, the returning close also violates a structural invalidation condition and the pattern cannot retry.
- A triangle first crosses before the window, inside the window and near its apex. Cover a qualifying attempt that confirms beyond 75% before the apex and one that expires at the apex.
- A flag is parallel, mildly convergent or widening. Verify that refitting cannot change a pending attempt and that the confirmed flag target is available before the prior high is cleared.
