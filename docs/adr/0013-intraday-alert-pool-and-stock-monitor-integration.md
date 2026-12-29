# Unified Intraday Alert Pool via ScheduleTask stock-monitor

Caisen needs intraday price alerts for user-confirmed `1d` `pure_neckline_bottom` setups while ScheduleTask already operates a `stock-monitor` task with trading-hour polling, quote fallback, same-day deduplication, and an interactive Feishu console. We decided to make Caisen PostgreSQL the single source of truth for immutable post-close `1d` `pure_neckline_bottom` price/geometry snapshots, editable **Pattern Quality Filter** thresholds, the Feishu main-card/dedup state, and Caisen-managed **Intraday Alert Pool** membership, while syncing user-confirmed entries into `stock-monitor` (`upper`/`lower` and tagged `note`) as the sole intraday quote-polling and alert-pushing engine. **Pre-Breakout Watch Mode** maps to `upper` (`Frozen Confirmation Price × (1 + buffer)`), and **Confirmed Pullback Follow-Up Mode** maps to `lower` (`Frozen Neckline projection + max(2 ticks, 0.5 × ATR14)`, with `upper` empty by default). All native `stock-monitor` features and user-manual symbols remain intact, and users can review patterns and confirm enrollment either in Caisen Web (with ECharts) or directly on Android Feishu cards.

## Considered Options

- **Independent `caisen-intraday` poller**: Would allow 3+ simultaneous thresholds per symbol (pullback, stop, target), but was rejected because it splits alerts into two separate pools and duplicates polling, quote fallback, and Feishu control infrastructure.
- **Auto-enrolling post-close picks without confirmation**: Rejected to avoid alert fatigue and ensure users can inspect patterns in Caisen Web before opting symbols into the **Intraday Alert Pool**.
- **MCP server and mobile PNG K-line rendering**: Dropped from scope because pattern inspection happens in Caisen Web ECharts, mobile Feishu cards stay lightweight text plus action buttons, and the main repository remains pure Python 3.9 without adding isolated `mcp` dependencies.

## Consequences

- ScheduleTask's `FeishuGateway` adds a minimal, toggleable, rollback-safe generic HMAC-signed callback forwarder so Feishu button actions and Caisen Web actions share the same Caisen backend service.
- Syncing to `stock-monitor` enforces conflict protection: Caisen must never silently overwrite a manually maintained `stock-monitor` entry for the same symbol.
- Post-close cleanup removes only Caisen-managed entries that have invalidated, completed breakout confirmation (prompting a separate decision to transition to **Confirmed Pullback Follow-Up Mode**), or exceeded `N=10` trading days without triggering; manual `stock-monitor` entries are never modified.
- Mobile Feishu embeds lightweight deterministic structural thumbnail PNGs (close curve, frozen neckline, touch anchors, and event marker — rendered via Pillow from `pattern_thumbnail`, cached by sha256 `img_key`) plus a one-line neckline anchor summary; zero OHLC candle slices are persisted solely for mobile chart rendering.
- Caisen Web `/alert-pool` acts as the unified management console over `stock-monitor` (viewing and maintaining both Caisen-managed and manually added symbols, editing bounds/notes, toggling per-symbol and master switches) in sync with Feishu `/stock`.
