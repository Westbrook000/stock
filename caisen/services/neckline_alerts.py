"""Core service layer for 1d pure_neckline_bottom recommendations, alert pool, and Feishu cards."""

from __future__ import annotations

import contextlib
import fcntl
import hashlib
import hmac
import json
import math
import os
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
from datetime import date
from pathlib import Path
from typing import Any, Generator, Mapping, Optional, Protocol

from caisen.services.thumbnail_renderer import (
    format_neckline_drawing_summary,
    render_thumbnail_png,
)
from caisen.storage.repository import StorageRepository, beijing_now_str

CONFIG_KEY = "default"
DELIVERY_STATE_KEY = "main"

MODE_CONFIRMED_PULLBACK = "confirmed_pullback"
MODE_PRE_BREAKOUT_WATCH = "pre_breakout_watch"

NOTE_PREFIX_CONFIRMED = "[Caisen 已确认回踩]"
NOTE_PREFIX_PRE_BREAKOUT = "[Caisen 待突破·非收盘确认]"
CAISEN_NOTE_PREFIX = "[Caisen "

PRE_BREAKOUT_LABEL_KINDS = frozenset(
    {"pending_breakout_confirmation", "below_boundary_proximity"}
)

CURATED_BOTTOM_PRESET: dict[str, Any] = {
    "min_bottom_formation_days": 365,
    "min_annualized_slope": -0.10,
    "max_bottom_position_ratio": 0.35,
    "min_bottom_touch_count": 3,
    "max_touch_gap_ratio": 0.72,
}

# Calibrated defaults from Experiments A & B (all editable via config API / CLI).
DEFAULT_ALERT_CONFIG: dict[str, Any] = {
    "confirmed_use_curated_filter": False,
    "watch_use_curated_filter": True,
    "watch_max_distance_atr": 2.0,
    "buffer_pct": 0.005,
    "expire_trading_days": 10,
    **CURATED_BOTTOM_PRESET,
}


class StockMonitorSyncAdapter(Protocol):
    """Port for syncing Caisen-managed entries into ScheduleTask stock-monitor."""

    def get_symbols(self) -> dict[str, dict[str, Any]]: ...

    def upsert_symbol(
        self,
        code: str,
        entry: dict[str, Any],
        *,
        dry_run: bool = False,
    ) -> dict[str, Any]: ...

    def remove_symbol(
        self,
        code: str,
        *,
        dry_run: bool = False,
    ) -> dict[str, Any]: ...

    def get_monitor_status(self) -> dict[str, Any]: ...

    def set_monitor_enabled(self, enabled: bool, *, dry_run: bool = False) -> dict[str, Any]: ...

    def save_monitor_symbol(
        self,
        code: str,
        entry: dict[str, Any],
        *,
        dry_run: bool = False,
    ) -> dict[str, Any]: ...

    def delete_monitor_symbol(self, code: str, *, dry_run: bool = False) -> dict[str, Any]: ...


class FeishuDeliveryClient(Protocol):
    """Port for sending and patching Feishu Card 2.0 messages."""

    def send_card(
        self,
        card: dict[str, Any],
        *,
        idempotency_key: Optional[str] = None,
        dry_run: bool = False,
    ) -> str: ...

    def patch_card(
        self,
        message_id: str,
        card: dict[str, Any],
        *,
        dry_run: bool = False,
    ) -> bool: ...

    def send_text(
        self,
        text: str,
        *,
        idempotency_key: Optional[str] = None,
        dry_run: bool = False,
    ) -> str: ...


class HttpStockMonitorSyncAdapter:
    """Loopback HTTP adapter talking to ScheduleTask's local API (127.0.0.1:8765)."""

    def __init__(self, base_url: str = "http://127.0.0.1:8765", task_id: str = "stock-monitor") -> None:
        self.base_url = base_url.rstrip("/")
        self.task_id = task_id

    def _get_task(self) -> dict[str, Any]:
        req = urllib.request.Request(f"{self.base_url}/api/tasks/{self.task_id}", method="GET")
        with urllib.request.urlopen(req, timeout=5) as resp:
            return dict(json.loads(resp.read().decode("utf-8")))

    def _put_task(self, payload: dict[str, Any]) -> dict[str, Any]:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req = urllib.request.Request(
            f"{self.base_url}/api/tasks/{self.task_id}",
            data=data,
            headers={"Content-Type": "application/json"},
            method="PUT",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            return dict(json.loads(resp.read().decode("utf-8")))

    def get_symbols(self) -> dict[str, dict[str, Any]]:
        task = self._get_task()
        cfg = task.get("config") or {}
        symbols = cfg.get("symbols") or {}
        return {str(k): dict(v) for k, v in symbols.items() if isinstance(v, dict)}

    def upsert_symbol(
        self,
        code: str,
        entry: dict[str, Any],
        *,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        try:
            task = self._get_task()
        except (urllib.error.URLError, OSError, ValueError) as exc:
            return {"ok": False, "status": "pending", "detail": f"无法连接 stock-monitor: {exc}"}
        cfg = dict(task.get("config") or {})
        symbols = dict(cfg.get("symbols") or {})
        existing = symbols.get(code)
        if isinstance(existing, dict):
            existing_note = str(existing.get("note") or "")
            if not existing_note.startswith(CAISEN_NOTE_PREFIX):
                return {
                    "ok": False,
                    "status": "conflict",
                    "detail": f"stock-monitor 已存在手动维护的标的 {code}，未覆盖",
                }
        if dry_run:
            return {"ok": True, "status": "dry_run", "detail": None}
        symbols[code] = dict(entry)
        cfg["symbols"] = symbols
        try:
            self._put_task({"config": cfg, "enabled": True})
        except (urllib.error.URLError, OSError, ValueError) as exc:
            return {"ok": False, "status": "pending", "detail": f"写入 stock-monitor 失败: {exc}"}
        return {"ok": True, "status": "synced", "detail": None}

    def remove_symbol(
        self,
        code: str,
        *,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        try:
            task = self._get_task()
        except (urllib.error.URLError, OSError, ValueError) as exc:
            return {"ok": False, "status": "pending", "detail": f"无法连接 stock-monitor: {exc}"}
        cfg = dict(task.get("config") or {})
        symbols = dict(cfg.get("symbols") or {})
        existing = symbols.get(code)
        if existing is None:
            return {"ok": True, "status": "not_found"}
        if isinstance(existing, dict):
            existing_note = str(existing.get("note") or "")
            if not existing_note.startswith(CAISEN_NOTE_PREFIX):
                return {"ok": False, "status": "skipped_manual"}
        if dry_run:
            return {"ok": True, "status": "dry_run"}
        del symbols[code]
        cfg["symbols"] = symbols
        try:
            self._put_task({"config": cfg})
        except (urllib.error.URLError, OSError, ValueError) as exc:
            return {"ok": False, "status": "pending", "detail": f"移除 stock-monitor 失败: {exc}"}
        return {"ok": True, "status": "removed"}

    def get_monitor_status(self) -> dict[str, Any]:
        try:
            task = self._get_task()
        except (urllib.error.URLError, OSError, ValueError) as exc:
            return {
                "reachable": False,
                "error": str(exc),
                "enabled": False,
                "schedule_summary": None,
                "data_source": "auto",
                "symbols": {},
                "state_symbols": {},
            }
        cfg = task.get("config") or {}
        state = task.get("state") or {}
        symbols = cfg.get("symbols") or {}
        state_symbols = state.get("symbols") or {}
        return {
            "reachable": True,
            "error": None,
            "enabled": bool(task.get("enabled", False)),
            "schedule_summary": task.get("schedule_summary"),
            "data_source": str(cfg.get("data_source") or "auto"),
            "symbols": {str(k): dict(v) for k, v in symbols.items() if isinstance(v, dict)},
            "state_symbols": {str(k): dict(v) for k, v in state_symbols.items() if isinstance(v, dict)},
        }

    def set_monitor_enabled(self, enabled: bool, *, dry_run: bool = False) -> dict[str, Any]:
        if dry_run:
            return {"ok": True, "enabled": bool(enabled), "dry_run": True}
        self._put_task({"enabled": bool(enabled)})
        return {"ok": True, "enabled": bool(enabled)}

    def save_monitor_symbol(
        self,
        code: str,
        entry: dict[str, Any],
        *,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        task = self._get_task()
        cfg = dict(task.get("config") or {})
        symbols = dict(cfg.get("symbols") or {})
        symbols[code] = dict(entry)
        cfg["symbols"] = symbols
        if not dry_run:
            self._put_task({"config": cfg})
        return {"ok": True, "code": code, "entry": dict(entry)}

    def delete_monitor_symbol(self, code: str, *, dry_run: bool = False) -> dict[str, Any]:
        task = self._get_task()
        cfg = dict(task.get("config") or {})
        symbols = dict(cfg.get("symbols") or {})
        if code not in symbols:
            return {"ok": True, "code": code, "status": "not_found"}
        del symbols[code]
        cfg["symbols"] = symbols
        if not dry_run:
            self._put_task({"config": cfg})
        return {"ok": True, "code": code, "status": "deleted"}


class LarkCliFeishuClient:
    """Thin wrapper over lark-cli with strict dry-run support."""

    def __init__(self, chat_id: Optional[str] = None, open_id: Optional[str] = None) -> None:
        self.chat_id = chat_id or os.environ.get("CAISEN_FEISHU_CHAT_ID") or ""
        self.open_id = open_id or os.environ.get("CAISEN_FEISHU_OWNER_OPEN_ID") or ""

    def _receive_args(self) -> list[str]:
        if self.chat_id:
            return ["--chat-id", self.chat_id]
        if self.open_id:
            return ["--open-id", self.open_id]
        return []

    @staticmethod
    def _compact_idem_key(key: str) -> str:
        if len(key) <= 48:
            return key
        digest = hashlib.sha256(key.encode("utf-8")).hexdigest()[:24]
        return f"caisen_{digest}"

    def _run_send(
        self,
        *,
        extra_args: list[str],
        payload: str,
        idempotency_key: Optional[str],
        label: str,
    ) -> str:
        cmd = [
            "lark-cli", "im", "+messages-send", "--as", "bot",
            *self._receive_args(),
        ]
        if idempotency_key:
            cmd.extend(["--idempotency-key", self._compact_idem_key(idempotency_key)])
        cmd.extend(extra_args)
        res = subprocess.run(
            cmd,
            input=payload,
            check=False,
            capture_output=True,
            text=True,
            timeout=15,
        )
        if res.returncode != 0:
            raise RuntimeError(
                f"lark-cli {label} failed ({res.returncode}): {res.stderr.strip() or res.stdout.strip()}"
            )
        parsed = json.loads(res.stdout or "{}")
        return str((parsed.get("data") or {}).get("message_id") or "")

    def send_card(
        self,
        card: dict[str, Any],
        *,
        idempotency_key: Optional[str] = None,
        dry_run: bool = False,
    ) -> str:
        if dry_run:
            return f"dry_run_card_{int(time.time())}"
        return self._run_send(
            extra_args=["--msg-type", "interactive", "--content", "-"],
            payload=json.dumps(card, ensure_ascii=False),
            idempotency_key=idempotency_key,
            label="send_card",
        )

    def patch_card(
        self,
        message_id: str,
        card: dict[str, Any],
        *,
        dry_run: bool = False,
    ) -> bool:
        if dry_run:
            return True
        cmd = [
            "lark-cli", "im", "messages", "patch", "--as", "bot",
            "--message-id", message_id,
            "--data", "-",
        ]
        payload = json.dumps({"content": json.dumps(card, ensure_ascii=False)}, ensure_ascii=False)
        res = subprocess.run(cmd, input=payload, check=False, capture_output=True, text=True, timeout=15)
        return res.returncode == 0

    def send_text(
        self,
        text: str,
        *,
        idempotency_key: Optional[str] = None,
        dry_run: bool = False,
    ) -> str:
        if dry_run:
            return f"dry_run_text_{int(time.time())}"
        return self._run_send(
            extra_args=["--text", "-"],
            payload=text,
            idempotency_key=idempotency_key,
            label="send_text",
        )

    def upload_image(
        self,
        png_bytes: bytes,
        *,
        dry_run: bool = False,
    ) -> Optional[str]:
        if dry_run or not png_bytes:
            return None
        with tempfile.TemporaryDirectory(prefix="caisen_thumb_") as tmp_dir:
            img_path = Path(tmp_dir) / "thumb.png"
            img_path.write_bytes(png_bytes)
            cmd = [
                "lark-cli", "im", "images", "create", "--as", "bot",
                "--data", json.dumps({"image_type": "message"}),
                "--file", "./thumb.png",
            ]
            res = subprocess.run(
                cmd,
                cwd=tmp_dir,
                check=False,
                capture_output=True,
                text=True,
                timeout=15,
            )
            if res.returncode != 0:
                return None
            try:
                parsed = json.loads(res.stdout or "{}")
            except json.JSONDecodeError:
                return None
            key = (parsed.get("data") or {}).get("image_key")
            return str(key) if key else None


def sign_feishu_callback(secret: str, timestamp: str, body: bytes) -> str:
    """Compute HMAC-SHA256 hex signature over ``{timestamp}.{body}``."""
    message = timestamp.encode("utf-8") + b"." + body
    return hmac.new(secret.encode("utf-8"), message, hashlib.sha256).hexdigest()


def verify_feishu_callback(
    secret: str,
    timestamp: Optional[str],
    signature: Optional[str],
    body: bytes,
    *,
    max_skew_seconds: int = 300,
    now_ts: Optional[float] = None,
) -> bool:
    """Validate HMAC-SHA256 signature and timestamp freshness window."""
    if not secret or not timestamp or not signature:
        return False
    try:
        ts_val = int(timestamp)
    except (TypeError, ValueError):
        return False
    now = time.time() if now_ts is None else now_ts
    if abs(now - ts_val) > max_skew_seconds:
        return False
    expected = sign_feishu_callback(secret, timestamp, body)
    return hmac.compare_digest(expected, signature)


def _finite_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _fmt_price(val: Any) -> str:
    num = _finite_float(val)
    if num is None:
        return "-"
    return f"{num:.3f}" if num < 10 else f"{num:.2f}"


def _fmt_pct(val: Any) -> str:
    num = _finite_float(val)
    if num is None:
        return "-"
    return f"{num * 100:.1f}%"


def _passes_bottom_quality(quality: Mapping[str, Any] | None, cfg: Mapping[str, Any]) -> bool:
    if not quality:
        return False
    fd = _finite_float(quality.get("formation_days"))
    sl = _finite_float(quality.get("annualized_slope"))
    pr = _finite_float(quality.get("position_ratio"))
    tc = _finite_float(quality.get("touch_count"))
    if fd is None or sl is None or pr is None or tc is None:
        return False
    passed = (
        fd >= float(cfg["min_bottom_formation_days"])
        and sl >= float(cfg["min_annualized_slope"])
        and pr <= float(cfg["max_bottom_position_ratio"])
        and tc >= float(cfg["min_bottom_touch_count"])
    )
    if not passed:
        return False
    max_gap_cfg = cfg.get("max_touch_gap_ratio")
    if max_gap_cfg is not None:
        gr = _finite_float(quality.get("max_touch_gap_ratio"))
        if gr is None or gr > float(max_gap_cfg) + 1e-12:
            return False
    return True


def _extract_watch_labels(raw_watch_item: Mapping[str, Any]) -> list[str]:
    out: list[str] = []
    for lbl in raw_watch_item.get("labels") or []:
        if isinstance(lbl, Mapping) and lbl.get("label_kind"):
            kind = str(lbl["label_kind"])
            if kind not in out:
                out.append(kind)
    return out


def _trading_days_between(start_date_str: Optional[str], end_date_str: Optional[str]) -> int:
    if not start_date_str or not end_date_str:
        return 0
    try:
        start = date.fromisoformat(str(start_date_str)[:10])
        end = date.fromisoformat(str(end_date_str)[:10])
    except ValueError:
        return 0
    if end <= start:
        return 0
    days = 0
    cur = start.toordinal() + 1
    end_ord = end.toordinal()
    while cur <= end_ord:
        if date.fromordinal(cur).weekday() < 5:
            days += 1
        cur += 1
    return days


def build_snapshot_from_scan_row(run_id: str, row: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    """Build an immutable 1d pure_neckline_bottom snapshot payload from a full scan result row."""
    action = str(row.get("action") or "")
    patterns = row.get("patterns") or []
    latest_date = str(row.get("latest_date") or "") or None
    data_warnings = list(row.get("data_warnings") or [])
    quality_status = str(row.get("quality_status") or "") or None

    if action == "CONSIDER_BUY":
        plan = row.get("selected_plan") or {}
        if not isinstance(plan, Mapping) or plan.get("timeframe") != "1d":
            return None
        pid = plan.get("pattern_id")
        dp = next(
            (
                p for p in patterns
                if isinstance(p, Mapping)
                and p.get("pattern_type") == "pure_neckline_bottom"
                and p.get("timeframe") == "1d"
                and (p.get("decision_pattern") is True or (pid and p.get("pattern_id") == pid))
            ),
            None,
        )
        if dp is None:
            return None
        exit_plan = plan.get("exit_plan") if isinstance(plan.get("exit_plan"), Mapping) else {}
        dyn_exit = exit_plan.get("dynamic_structure_exit") if isinstance(exit_plan, Mapping) else {}
        if not isinstance(dyn_exit, Mapping):
            dyn_exit = {}
        entry_price = _finite_float(plan.get("entry_price"))
        stop_price = _finite_float(plan.get("stop"))
        structure_exit_price = _finite_float(
            plan.get("next_session_price")
            or (exit_plan.get("next_session_price") if isinstance(exit_plan, Mapping) else None)
            or dyn_exit.get("next_session_price")
        )
        frozen_neckline = _finite_float(
            plan.get("structure_level")
            or dyn_exit.get("neckline")
        )
        atr14 = _finite_float(dyn_exit.get("confirmation_atr14"))
        tick = 0.001 if str(row.get("kind") or "") == "etf" else 0.01
        pullback_upper = (
            frozen_neckline + max(2.0 * tick, 0.5 * atr14)
            if frozen_neckline is not None and atr14 is not None
            else frozen_neckline
        )
        quality = dict(dp.get("quality") or {}) if isinstance(dp.get("quality"), Mapping) else {}
        return {
            "run_id": run_id,
            "code": str(row.get("code") or ""),
            "kind": str(row.get("kind") or "stock"),
            "name": str(row.get("name") or row.get("code") or ""),
            "action": "CONSIDER_BUY",
            "mode": MODE_CONFIRMED_PULLBACK,
            "pattern_id": str(dp.get("pattern_id") or pid or "") or None,
            "latest_date": latest_date,
            "data_lag_days": 0,
            "quality_status": quality_status,
            "data_warnings": data_warnings,
            "entry_price": entry_price,
            "stop_price": stop_price,
            "structure_exit_price": structure_exit_price,
            "measured_target_price": _finite_float(plan.get("measured_target_price")),
            "reward_risk": _finite_float(plan.get("reward_risk")),
            "frozen_neckline_price": frozen_neckline,
            "required_close": None,
            "pullback_upper_edge": pullback_upper,
            "distance_atr": None,
            "watch_labels": [],
            "quality": quality,
            "geometry": {
                "formation_days": quality.get("formation_days"),
                "annualized_slope": quality.get("annualized_slope"),
                "touch_count": quality.get("touch_count"),
                "position_ratio": quality.get("position_ratio"),
                **({"thumbnail": dp.get("thumbnail")} if dp.get("thumbnail") is not None else {}),
                **({"neckline_anchors": dp.get("neckline_anchors")} if dp.get("neckline_anchors") is not None else {}),
                **({"structure_bottom_price": dp.get("structure_bottom_price")} if dp.get("structure_bottom_price") is not None else {}),
            },
        }

    if action == "WATCH":
        watch_items = [
            w for w in (row.get("watch") or [])
            if isinstance(w, Mapping)
            and w.get("pattern_type") == "pure_neckline_bottom"
            and w.get("timeframe") == "1d"
        ]
        if not watch_items:
            return None
        def _watch_dist_key(w: Mapping[str, Any]) -> float:
            d = _finite_float(w.get("distance_atr"))
            return d if d is not None else 999.0

        chosen = min(watch_items, key=_watch_dist_key)
        labels = _extract_watch_labels(chosen)
        req_close = _finite_float(chosen.get("required_close"))
        if req_close is None:
            for lbl in chosen.get("labels") or []:
                if isinstance(lbl, Mapping) and _finite_float(lbl.get("required_close")) is not None:
                    req_close = _finite_float(lbl.get("required_close"))
                    break
        boundary = _finite_float(chosen.get("boundary"))
        pid = chosen.get("pattern_id")
        pat = next(
            (
                p for p in patterns
                if isinstance(p, Mapping)
                and p.get("pattern_type") == "pure_neckline_bottom"
                and p.get("timeframe") == "1d"
                and (not pid or p.get("pattern_id") == pid)
            ),
            None,
        ) or next(
            (
                p for p in patterns
                if isinstance(p, Mapping)
                and p.get("pattern_type") == "pure_neckline_bottom"
                and p.get("timeframe") == "1d"
            ),
            None,
        )
        quality = dict(pat.get("quality") or {}) if pat and isinstance(pat.get("quality"), Mapping) else {}
        return {
            "run_id": run_id,
            "code": str(row.get("code") or ""),
            "kind": str(row.get("kind") or "stock"),
            "name": str(row.get("name") or row.get("code") or ""),
            "action": "WATCH",
            "mode": MODE_PRE_BREAKOUT_WATCH,
            "pattern_id": str(pid or (pat.get("pattern_id") if pat else "") or "") or None,
            "latest_date": latest_date,
            "data_lag_days": 0,
            "quality_status": quality_status,
            "data_warnings": data_warnings,
            "entry_price": None,
            "stop_price": None,
            "structure_exit_price": None,
            "measured_target_price": None,
            "reward_risk": None,
            "frozen_neckline_price": boundary,
            "required_close": req_close if req_close is not None else boundary,
            "pullback_upper_edge": None,
            "distance_atr": _finite_float(chosen.get("distance_atr")),
            "watch_labels": labels,
            "quality": quality,
            "geometry": {
                "formation_days": quality.get("formation_days"),
                "annualized_slope": quality.get("annualized_slope"),
                "touch_count": quality.get("touch_count"),
                "position_ratio": quality.get("position_ratio"),
                **({"thumbnail": pat.get("thumbnail")} if pat and pat.get("thumbnail") is not None else {}),
                **({"neckline_anchors": pat.get("neckline_anchors")} if pat and pat.get("neckline_anchors") is not None else {}),
                **({"structure_bottom_price": pat.get("structure_bottom_price")} if pat and pat.get("structure_bottom_price") is not None else {}),
            },
        }

    return None


@contextlib.contextmanager
def full_scan_single_flight_lock(lock_path: Path) -> Generator[bool, None, None]:
    """Acquire a non-blocking cross-process exclusive lock for full-market scans."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o644)
    acquired = False
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            acquired = True
        except BlockingIOError:
            acquired = False
        yield acquired
    finally:
        if acquired:
            try:
                fcntl.flock(fd, fcntl.LOCK_UN)
            except OSError:
                pass
        os.close(fd)


def _callback_value(kind: str, run_id: str, code: str = "") -> dict[str, Any]:
    val: dict[str, Any] = {
        "source": "external_task",
        "task_id": "caisen-neckline",
        "kind": kind,
        "run_id": run_id,
    }
    if code:
        val["code"] = code
    return val


def _format_position_label(ratio: Any) -> Optional[str]:
    num = _finite_float(ratio)
    if num is None:
        return None
    pct = f"{round(num * 100)}%"
    if num < 0.35:
        return f"低位{pct}"
    if num < 0.65:
        return f"中位{pct}"
    return f"高位{pct}"


def _format_quality_summary(quality: Mapping[str, Any] | None) -> str:
    if not quality:
        return "形态指标暂缺"
    parts: list[str] = []
    if quality.get("formation_days") is not None:
        parts.append(f"{int(float(quality['formation_days']))}天")
    if quality.get("annualized_slope") is not None:
        parts.append(f"年化{_fmt_pct(quality['annualized_slope'])}")
    if quality.get("touch_count") is not None:
        parts.append(f"{int(float(quality['touch_count']))}触点")
    if quality.get("max_touch_gap_ratio") is not None:
        parts.append(f"间隔比{float(quality['max_touch_gap_ratio']):.2f}")
    pos_label = _format_position_label(quality.get("position_ratio"))
    if pos_label:
        parts.append(pos_label)
    return " · ".join(parts) if parts else "形态指标暂缺"


def build_main_card(
    recs: Mapping[str, Any],
    *,
    pool_count: int,
    run_id: str,
    cleanup_summary: Optional[str] = None,
    img_keys: Optional[Mapping[str, str]] = None,
) -> dict[str, Any]:
    """Build deterministic mobile-first Feishu Card 2.0 persistent main card."""
    confirmed = list(recs.get("confirmed_pullback") or [])
    watch = list(recs.get("pre_breakout_watch") or [])
    latest_date = str(recs.get("latest_date") or "未知日期")
    ref_tag = f"参考（截至 {latest_date} 收盘）"
    max_per_group = 5

    elements: list[dict[str, Any]] = [
        {
            "tag": "markdown",
            "content": f"**{ref_tag}**\n托管池 **{pool_count}** 只 · 批次 `{run_id[:8]}`",
        }
    ]
    if cleanup_summary:
        elements.append({"tag": "markdown", "content": f"🧹 {cleanup_summary}"})

    total_recs = len(confirmed) + len(watch)
    if total_recs > 0:
        elements.append(
            {
                "tag": "button",
                "text": {"tag": "plain_text", "content": f"批量纳入推荐（{total_recs}只）"},
                "type": "primary",
                "behaviors": [
                    {"type": "callback", "value": _callback_value("caisen.enroll_batch", run_id)}
                ],
            }
        )
    else:
        raw_cb_count = len(recs.get("raw_confirmed_pullback") or [])
        elements.append(
            {
                "tag": "markdown",
                "content": "今日严选 **0** 只" + (f"（次级原始已确认候选 {raw_cb_count} 只，可在网页查看）" if raw_cb_count else ""),
            }
        )

    if confirmed:
        elements.append({"tag": "markdown", "content": f"**已确认跟踪回调（{len(confirmed)}只）**"})
        for item in confirmed[:max_per_group]:
            code = str(item["code"])
            name = str(item.get("name") or code)
            lines = [
                f"**{name}** {code}",
                _format_quality_summary(item.get("quality")),
            ]
            price_bits: list[str] = []
            entry_str = _fmt_price(item.get("entry_price"))
            target_str = _fmt_price(item.get("measured_target_price"))
            rr_val = _finite_float(item.get("reward_risk"))
            if entry_str != "-" and target_str != "-":
                seg = f"收盘 {entry_str} → 目标 {target_str}"
                if rr_val is not None:
                    seg += f"（盈亏比 {rr_val:.1f}）"
                price_bits.append(seg)
            elif target_str != "-":
                price_bits.append(f"目标 {target_str}")
            pullback_str = _fmt_price(item.get("pullback_upper_edge"))
            if pullback_str != "-":
                price_bits.append(f"**纳入后盯：跌回 {pullback_str} 提醒**")
            else:
                price_bits.append("缺冻结价，需重扫")
            lines.extend(price_bits)
            drawing_line = format_neckline_drawing_summary(item.get("geometry"))
            if drawing_line:
                lines.append(drawing_line)
            elements.append({"tag": "markdown", "content": "\n".join(lines)})
            if img_keys and code in img_keys:
                elements.append(
                    {
                        "tag": "img",
                        "img_key": img_keys[code],
                        "mode": "fit_horizontal",
                        "alt": {"tag": "plain_text", "content": f"{name} {code} 颈线缩略图"},
                    }
                )
            elements.append(
                {
                    "tag": "column_set",
                    "flex_mode": "none",
                    "columns": [
                        {
                            "tag": "column",
                            "width": "weighted",
                            "weight": 1,
                            "elements": [
                                {
                                    "tag": "button",
                                    "text": {"tag": "plain_text", "content": "纳入"},
                                    "type": "primary",
                                    "behaviors": [
                                        {
                                            "type": "callback",
                                            "value": _callback_value("caisen.enroll", run_id, code),
                                        }
                                    ],
                                }
                            ],
                        },
                        {
                            "tag": "column",
                            "width": "weighted",
                            "weight": 1,
                            "elements": [
                                {
                                    "tag": "button",
                                    "text": {"tag": "plain_text", "content": "移出"},
                                    "type": "default",
                                    "behaviors": [
                                        {
                                            "type": "callback",
                                            "value": _callback_value("caisen.remove", run_id, code),
                                        }
                                    ],
                                }
                            ],
                        },
                    ],
                }
            )
        if len(confirmed) > max_per_group:
            elements.append(
                {
                    "tag": "markdown",
                    "content": f"<font color='grey'>其余 {len(confirmed) - max_per_group} 只请在电脑端「颈线提醒池」看图确认</font>",
                }
            )

    if watch:
        elements.append({"tag": "markdown", "content": f"**待突破观察（{len(watch)}只）**"})
        for item in watch[:max_per_group]:
            code = str(item["code"])
            name = str(item.get("name") or code)
            dist_val = _finite_float(item.get("distance_atr"))
            dist_prefix = f"距突破 {dist_val:.2f} ATR · " if dist_val is not None else ""
            upper_str = _fmt_price(item.get("trigger_upper_price"))
            watch_line = (
                f"{dist_prefix}**纳入后盯：涨破 {upper_str} 提醒（盘中触价·非收盘确认）**"
                if upper_str != "-"
                else "缺冻结价，需重扫"
            )
            lines = [
                f"**{name}** {code}",
                _format_quality_summary(item.get("quality")),
                watch_line,
            ]
            drawing_line = format_neckline_drawing_summary(item.get("geometry"))
            if drawing_line:
                lines.append(drawing_line)
            elements.append({"tag": "markdown", "content": "\n".join(lines)})
            if img_keys and code in img_keys:
                elements.append(
                    {
                        "tag": "img",
                        "img_key": img_keys[code],
                        "mode": "fit_horizontal",
                        "alt": {"tag": "plain_text", "content": f"{name} {code} 颈线缩略图"},
                    }
                )
            elements.append(
                {
                    "tag": "column_set",
                    "flex_mode": "none",
                    "columns": [
                        {
                            "tag": "column",
                            "width": "weighted",
                            "weight": 1,
                            "elements": [
                                {
                                    "tag": "button",
                                    "text": {"tag": "plain_text", "content": "纳入"},
                                    "type": "default",
                                    "behaviors": [
                                        {
                                            "type": "callback",
                                            "value": _callback_value("caisen.enroll", run_id, code),
                                        }
                                    ],
                                }
                            ],
                        },
                        {
                            "tag": "column",
                            "width": "weighted",
                            "weight": 1,
                            "elements": [
                                {
                                    "tag": "button",
                                    "text": {"tag": "plain_text", "content": "忽略"},
                                    "type": "default",
                                    "behaviors": [
                                        {
                                            "type": "callback",
                                            "value": _callback_value("caisen.ignore", run_id, code),
                                        }
                                    ],
                                }
                            ],
                        },
                    ],
                }
            )
        if len(watch) > max_per_group:
            elements.append(
                {
                    "tag": "markdown",
                    "content": f"<font color='grey'>其余 {len(watch) - max_per_group} 只请在电脑端「颈线提醒池」看图确认</font>",
                }
            )

    return {
        "schema": "2.0",
        "config": {"width_mode": "fill"},
        "header": {
            "template": "blue",
            "title": {"tag": "plain_text", "content": "Caisen 纯颈线大底精选"},
            "subtitle": {"tag": "plain_text", "content": f"截至 {latest_date} · 池 {pool_count}只"},
        },
        "body": {"vertical_spacing": "small", "elements": elements},
    }


def build_recommendation_alert_card(
    recs: Mapping[str, Any],
    *,
    run_id: str,
) -> dict[str, Any]:
    """Build push notification card sent only when new curated recommendations exist."""
    confirmed = list(recs.get("confirmed_pullback") or [])
    watch = list(recs.get("pre_breakout_watch") or [])
    total = len(confirmed) + len(watch)
    latest_date = str(recs.get("latest_date") or "未知日期")

    lines = [f"参考（截至 {latest_date} 收盘）"]
    if confirmed:
        lines.append(f"• **已确认回调**：{len(confirmed)}只（" + "、".join(str(x["code"]) for x in confirmed[:5]) + "）")
    if watch:
        lines.append(f"• **待突破观察（盘中触价·非收盘确认）**：{len(watch)}只（" + "、".join(str(x["code"]) for x in watch[:5]) + "）")
    lines.append("可在电脑端「颈线提醒池」看图确认，或点下方直接纳入。")

    return {
        "schema": "2.0",
        "config": {"width_mode": "fill"},
        "header": {
            "template": "orange",
            "title": {"tag": "plain_text", "content": f"新增 {total} 只纯颈线大底推荐"},
            "subtitle": {"tag": "plain_text", "content": f"截至 {latest_date}"},
        },
        "body": {
            "vertical_spacing": "small",
            "elements": [
                {"tag": "markdown", "content": "\n".join(lines)},
                {
                    "tag": "button",
                    "text": {"tag": "plain_text", "content": f"批量纳入推荐（{total}只）"},
                    "type": "primary",
                    "behaviors": [
                        {"type": "callback", "value": _callback_value("caisen.enroll_batch", run_id)}
                    ],
                },
            ],
        },
    }


class NecklineAlertService:
    """Single core service powering FastAPI, CLI, Feishu cards, and stock-monitor sync."""

    def __init__(
        self,
        repo: StorageRepository,
        *,
        sync_adapter: Optional[StockMonitorSyncAdapter] = None,
        feishu_client: Optional[FeishuDeliveryClient] = None,
        webhook_secret: Optional[str] = None,
        owner_open_id: Optional[str] = None,
        allowed_chat_id: Optional[str] = None,
    ) -> None:
        self.repo = repo
        self.sync_adapter = sync_adapter or HttpStockMonitorSyncAdapter()
        self.feishu_client = feishu_client or LarkCliFeishuClient()
        self.webhook_secret = webhook_secret if webhook_secret is not None else os.environ.get("CAISEN_FEISHU_WEBHOOK_SECRET", "")
        self.owner_open_id = owner_open_id if owner_open_id is not None else os.environ.get("CAISEN_FEISHU_OWNER_OPEN_ID", "")
        self.allowed_chat_id = allowed_chat_id if allowed_chat_id is not None else os.environ.get("CAISEN_FEISHU_CHAT_ID", "")

    def get_config(self) -> dict[str, Any]:
        stored = self.repo.get_alert_pool_config(CONFIG_KEY) or {}
        merged = dict(DEFAULT_ALERT_CONFIG)
        merged.update(stored)
        return merged

    def update_config(self, updates: Mapping[str, Any]) -> dict[str, Any]:
        current = self.get_config()
        allowed = set(DEFAULT_ALERT_CONFIG.keys())
        for key, val in updates.items():
            if key not in allowed:
                raise ValueError(f"不支持的配置项：{key}")
            current[key] = val
        self.repo.save_alert_pool_config(CONFIG_KEY, current)
        return current

    def resolve_latest_completed_run_id(self) -> Optional[str]:
        runs, _ = self.repo.list_scan_runs(limit=20, offset=0, include_small=False)
        for run in runs:
            if run.get("status") == "completed":
                return str(run["run_id"])
        return None

    def get_snapshot(self, run_id: str, code: str) -> Optional[dict[str, Any]]:
        return self.repo.get_neckline_snapshot(run_id, code)

    def _enrich_watch_trigger(self, snap: dict[str, Any], buffer_pct: float) -> dict[str, Any]:
        enriched = dict(snap)
        req = _finite_float(snap.get("required_close"))
        enriched["trigger_upper_price"] = (
            round(req * (1.0 + buffer_pct), 4) if req is not None else None
        )
        return enriched

    def get_recommendations(
        self,
        run_id: Optional[str] = None,
        *,
        strict: Optional[bool] = None,
    ) -> dict[str, Any]:
        target_run_id = run_id if run_id and run_id != "latest" else self.resolve_latest_completed_run_id()
        cfg = self.get_config()
        buffer_pct = float(cfg["buffer_pct"])
        if not target_run_id:
            return {
                "run_id": None,
                "latest_date": None,
                "has_frozen_snapshots": False,
                "config": cfg,
                "confirmed_pullback": [],
                "pre_breakout_watch": [],
                "raw_confirmed_pullback": [],
                "raw_pre_breakout_watch": [],
            }

        snapshots = self.repo.list_neckline_snapshots(target_run_id)
        has_frozen = bool(snapshots)
        raw_confirmed: list[dict[str, Any]] = []
        raw_watch: list[dict[str, Any]] = []

        if has_frozen:
            for snap in snapshots:
                if snap.get("mode") == MODE_CONFIRMED_PULLBACK:
                    raw_confirmed.append(dict(snap))
                elif snap.get("mode") == MODE_PRE_BREAKOUT_WATCH:
                    labels = set(snap.get("watch_labels") or [])
                    if not labels or (labels & PRE_BREAKOUT_LABEL_KINDS):
                        raw_watch.append(self._enrich_watch_trigger(snap, buffer_pct))
        else:
            # Pre-launch run fallback: query exact rows but mark clearly as unfrozen
            rows = self.repo.query_neckline_1d_candidates(target_run_id)
            for row in rows:
                built = build_snapshot_from_scan_row(target_run_id, row)
                if built is None:
                    continue
                if built["mode"] == MODE_CONFIRMED_PULLBACK:
                    raw_confirmed.append(built)
                else:
                    labels = set(built.get("watch_labels") or [])
                    if not labels or (labels & PRE_BREAKOUT_LABEL_KINDS):
                        raw_watch.append(self._enrich_watch_trigger(built, buffer_pct))

        # Backfill thumbnail geometry from scan_results.patterns_json for runs created before
        # thumbnails were persisted in neckline_snapshots.
        missing_thumb_codes = {
            str(s["code"])
            for s in (raw_confirmed + raw_watch)
            if not ((s.get("geometry") or {}).get("thumbnail"))
        }
        if missing_thumb_codes:
            try:
                rows = self.repo.query_neckline_1d_candidates(target_run_id)
                thumb_by_code: dict[str, Any] = {}
                for row in rows:
                    c = str(row.get("code") or "")
                    if c not in missing_thumb_codes:
                        continue
                    pats = row.get("patterns") or []
                    p1d = next(
                        (
                            p for p in pats
                            if isinstance(p, Mapping)
                            and p.get("pattern_type") == "pure_neckline_bottom"
                            and p.get("timeframe") == "1d"
                            and p.get("thumbnail") is not None
                        ),
                        None,
                    )
                    if p1d is not None:
                        thumb_by_code[c] = p1d["thumbnail"]
                for s in raw_confirmed + raw_watch:
                    c = str(s["code"])
                    if c in thumb_by_code:
                        geom = dict(s.get("geometry") or {})
                        geom["thumbnail"] = thumb_by_code[c]
                        s["geometry"] = geom
            except Exception:
                pass

        use_cb_filter = bool(strict) if strict is not None else bool(cfg["confirmed_use_curated_filter"])
        use_w_filter = bool(strict) if strict is not None else bool(cfg["watch_use_curated_filter"])
        max_dist = float(cfg["watch_max_distance_atr"])

        confirmed_out = (
            [s for s in raw_confirmed if _passes_bottom_quality(s.get("quality"), cfg)]
            if use_cb_filter
            else raw_confirmed
        )
        watch_out = [
            s
            for s in raw_watch
            if (_finite_float(s.get("distance_atr")) is None or float(s["distance_atr"]) <= max_dist)
            and (not use_w_filter or _passes_bottom_quality(s.get("quality"), cfg))
        ]

        dates = [str(s["latest_date"]) for s in (raw_confirmed + raw_watch) if s.get("latest_date")]
        latest_date = max(dates) if dates else None

        return {
            "run_id": target_run_id,
            "latest_date": latest_date,
            "has_frozen_snapshots": has_frozen,
            "config": cfg,
            "confirmed_pullback": confirmed_out,
            "pre_breakout_watch": watch_out,
            "raw_confirmed_pullback": raw_confirmed,
            "raw_pre_breakout_watch": raw_watch,
        }

    def list_pool(self, *, status: Optional[str] = None) -> list[dict[str, Any]]:
        return self.repo.list_alert_pool_entries(status=status)

    def _build_monitor_entry(
        self,
        snap: Mapping[str, Any],
        buffer_pct: float,
    ) -> tuple[Optional[float], Optional[float], str]:
        latest_date = str(snap.get("latest_date") or "未知日期")
        mode = str(snap.get("mode") or "")
        if mode == MODE_CONFIRMED_PULLBACK:
            lower = _finite_float(snap.get("pullback_upper_edge"))
            note = (
                f"{NOTE_PREFIX_CONFIRMED} 截至 {latest_date} 收盘 | "
                f"入场参考 {_fmt_price(snap.get('entry_price'))} | "
                f"止损(-8%) {_fmt_price(snap.get('stop_price'))} | "
                f"结构退出 {_fmt_price(snap.get('structure_exit_price'))}"
            )
            return None, lower, note
        req = _finite_float(snap.get("required_close"))
        upper = round(req * (1.0 + buffer_pct), 4) if req is not None else None
        note = (
            f"{NOTE_PREFIX_PRE_BREAKOUT} 截至 {latest_date} 收盘 | "
            f"冻结确认参考 {_fmt_price(req)}"
        )
        return upper, None, note

    def enroll_symbol(
        self,
        code: str,
        *,
        run_id: Optional[str] = None,
        enrolled_via: str = "web",
        dry_run: bool = False,
    ) -> dict[str, Any]:
        target_run_id = run_id if run_id and run_id != "latest" else self.resolve_latest_completed_run_id()
        if not target_run_id:
            raise ValueError("未找到已完成的扫描批次")
        snap = self.repo.get_neckline_snapshot(target_run_id, code)
        if snap is None:
            raise ValueError(f"批次 {target_run_id} 中不存在 {code} 的不可变快照")

        cfg = self.get_config()
        upper, lower, note = self._build_monitor_entry(snap, float(cfg["buffer_pct"]))
        sync_res = self.sync_adapter.upsert_symbol(
            code,
            {
                "name": str(snap.get("name") or code),
                "upper": upper,
                "lower": lower,
                "enabled": True,
                "note": note,
            },
            dry_run=dry_run,
        )
        entry = {
            "code": code,
            "kind": str(snap.get("kind") or "stock"),
            "name": str(snap.get("name") or code),
            "mode": str(snap.get("mode") or ""),
            "source_run_id": target_run_id,
            "pattern_id": snap.get("pattern_id"),
            "enrolled_trading_date": snap.get("latest_date") or beijing_now_str()[:10],
            "enrolled_via": enrolled_via,
            "upper_price": upper,
            "lower_price": lower,
            "note": note,
            "sync_status": str(sync_res.get("status") or "pending"),
            "status": "active",
            "removal_reason": None,
            "conflict_detail": sync_res.get("detail"),
        }
        if not dry_run:
            return self.repo.upsert_alert_pool_entry(entry)
        return entry

    def enroll_batch(
        self,
        run_id: Optional[str] = None,
        *,
        enrolled_via: str = "web",
        dry_run: bool = False,
    ) -> dict[str, Any]:
        recs = self.get_recommendations(run_id)
        target_run_id = recs.get("run_id")
        if not target_run_id:
            return {"run_id": None, "enrolled": [], "conflicts": []}
        enrolled: list[dict[str, Any]] = []
        conflicts: list[dict[str, Any]] = []
        for item in list(recs["confirmed_pullback"]) + list(recs["pre_breakout_watch"]):
            res = self.enroll_symbol(
                str(item["code"]),
                run_id=target_run_id,
                enrolled_via=enrolled_via,
                dry_run=dry_run,
            )
            if res.get("sync_status") == "conflict":
                conflicts.append(res)
            else:
                enrolled.append(res)
        return {"run_id": target_run_id, "enrolled": enrolled, "conflicts": conflicts}

    def remove_symbol(
        self,
        code: str,
        *,
        reason: str = "manual",
        dry_run: bool = False,
    ) -> dict[str, Any]:
        sync_res = self.sync_adapter.remove_symbol(code, dry_run=dry_run)
        if not dry_run:
            self.repo.mark_alert_pool_removed(code, reason=reason)
        return {"code": code, "reason": reason, "sync": sync_res}

    def run_post_close_cleanup(
        self,
        run_id: str,
        *,
        current_trading_date: str,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        cfg = self.get_config()
        expire_days = int(cfg["expire_trading_days"])
        active_entries = self.repo.list_alert_pool_entries(status="active")
        latest_snaps = {str(s["code"]): s for s in self.repo.list_neckline_snapshots(run_id)}

        removed: list[str] = []
        breakout_prompts: list[str] = []

        for entry in active_entries:
            code = str(entry["code"])
            mode = str(entry.get("mode") or "")
            snap = latest_snaps.get(code)
            elapsed = _trading_days_between(entry.get("enrolled_trading_date"), current_trading_date)

            if mode == MODE_PRE_BREAKOUT_WATCH and snap is not None and snap.get("mode") == MODE_CONFIRMED_PULLBACK:
                self.remove_symbol(code, reason="breakout_confirmed", dry_run=dry_run)
                removed.append(code)
                breakout_prompts.append(code)
                continue

            if snap is None:
                # A confirmed_pullback entry often transitions to WAIT/HOLD on T+1 while waiting
                # to pull back to the neckline. Keep it active as long as scan_results still shows
                # a non-terminal 1d pure_neckline_bottom pattern for that symbol.
                still_active_in_scan = False
                if mode == MODE_CONFIRMED_PULLBACK:
                    matched_rows, _ = self.repo.query_scan_results(run_id, search=code, limit=10)
                    exact_row = next((r for r in matched_rows if str(r.get("code")) == code), None)
                    if exact_row is not None:
                        still_active_in_scan = any(
                            isinstance(p, Mapping)
                            and p.get("pattern_type") == "pure_neckline_bottom"
                            and p.get("timeframe") == "1d"
                            and p.get("state") not in ("invalidated", "expired", "failed", "completed", "target_hit")
                            for p in (exact_row.get("patterns") or [])
                        )
                if not still_active_in_scan:
                    self.remove_symbol(code, reason="invalidated", dry_run=dry_run)
                    removed.append(code)
                    continue

            if elapsed > expire_days:
                self.remove_symbol(code, reason=f"expired_{expire_days}d", dry_run=dry_run)
                removed.append(code)

        return {"removed": removed, "breakout_confirmed_prompts": breakout_prompts}

    def _resolve_thumbnail_img_keys(
        self,
        recs: Mapping[str, Any],
        *,
        dry_run: bool = False,
    ) -> dict[str, str]:
        if dry_run:
            return {}
        upload_fn = getattr(self.feishu_client, "upload_image", None)
        if not callable(upload_fn):
            return {}

        cache_state = self.repo.get_feishu_delivery_state("img_cache")
        cache: dict[str, str] = {}
        if cache_state and isinstance(cache_state.get("meta"), Mapping):
            cache = {str(k): str(v) for k, v in cache_state["meta"].items() if v}

        items = list(recs.get("confirmed_pullback") or [])[:5] + list(recs.get("pre_breakout_watch") or [])[:5]
        img_keys: dict[str, str] = {}
        cache_dirty = False

        for item in items:
            code = str(item.get("code") or "")
            geom = item.get("geometry")
            thumb = geom.get("thumbnail") if isinstance(geom, Mapping) else None
            if not code or not isinstance(thumb, Mapping):
                continue
            try:
                png_bytes = render_thumbnail_png(thumb)
            except Exception:
                continue
            digest = hashlib.sha256(png_bytes).hexdigest()
            cached = cache.get(digest)
            if cached:
                img_keys[code] = cached
                continue
            try:
                uploaded = upload_fn(png_bytes, dry_run=dry_run)
            except Exception:
                uploaded = None
            if isinstance(uploaded, str) and uploaded:
                cache[digest] = uploaded
                img_keys[code] = uploaded
                cache_dirty = True

        if cache_dirty:
            # Keep bounded cache size
            if len(cache) > 200:
                keys_to_keep = list(cache.keys())[-200:]
                cache = {k: cache[k] for k in keys_to_keep}
            self.repo.save_feishu_delivery_state(
                "img_cache",
                main_message_id=None,
                last_run_id=None,
                meta=cache,
            )

        return img_keys

    def get_unified_monitor_pool(self) -> dict[str, Any]:
        status = self.sync_adapter.get_monitor_status()
        symbols = status.get("symbols") or {}
        state_symbols = status.get("state_symbols") or {}
        managed_entries = {e["code"]: e for e in self.repo.list_alert_pool_entries(status="active")}
        latest_run_id = self.resolve_latest_completed_run_id()
        latest_snaps: dict[str, dict[str, Any]] = {}
        if latest_run_id:
            latest_snaps = {str(s["code"]): s for s in self.repo.list_neckline_snapshots(latest_run_id)}

        items: list[dict[str, Any]] = []
        for code, entry in sorted(symbols.items()):
            note = str(entry.get("note") or "")
            managed = managed_entries.get(code)
            if note.startswith(NOTE_PREFIX_CONFIRMED):
                source = "caisen_confirmed"
            elif note.startswith(NOTE_PREFIX_PRE_BREAKOUT):
                source = "caisen_watch"
            elif managed is not None:
                source = f"caisen_{managed.get('mode') or 'managed'}"
            else:
                source = "manual"
            snap = latest_snaps.get(code)
            quote = (state_symbols.get(code) or {}).get("latest_quote") if isinstance(state_symbols.get(code), Mapping) else None
            items.append(
                {
                    "code": code,
                    "name": str(entry.get("name") or (managed.get("name") if managed else "") or code),
                    "upper": _finite_float(entry.get("upper")),
                    "lower": _finite_float(entry.get("lower")),
                    "enabled": bool(entry.get("enabled", True)),
                    "note": note,
                    "source": source,
                    "latest_quote": dict(quote) if isinstance(quote, Mapping) else None,
                    "mode": managed.get("mode") if managed else None,
                    "sync_status": managed.get("sync_status") if managed else "manual",
                    "geometry": snap.get("geometry") if snap else None,
                }
            )
        return {
            "reachable": bool(status.get("reachable", False)),
            "error": status.get("error"),
            "enabled": bool(status.get("enabled", False)),
            "schedule_summary": status.get("schedule_summary"),
            "data_source": str(status.get("data_source") or "auto"),
            "items": items,
            "total": len(items),
        }

    def set_monitor_enabled(self, enabled: bool, *, dry_run: bool = False) -> dict[str, Any]:
        return self.sync_adapter.set_monitor_enabled(enabled, dry_run=dry_run)

    def save_monitor_symbol(
        self,
        code: str,
        entry: Mapping[str, Any],
        *,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        clean = {
            "name": str(entry.get("name") or code).strip(),
            "upper": _finite_float(entry.get("upper")),
            "lower": _finite_float(entry.get("lower")),
            "enabled": bool(entry.get("enabled", True)),
            "note": str(entry.get("note") or "").strip(),
        }
        if clean["upper"] is not None and clean["lower"] is not None and clean["upper"] <= clean["lower"]:
            raise ValueError("上限必须大于下限")
        res = self.sync_adapter.save_monitor_symbol(code, clean, dry_run=dry_run)
        if not dry_run:
            existing = self.repo.get_alert_pool_entry(code)
            if existing is not None and existing.get("status") == "active":
                existing["upper_price"] = clean["upper"]
                existing["lower_price"] = clean["lower"]
                existing["note"] = clean["note"]
                existing["sync_status"] = "synced"
                self.repo.upsert_alert_pool_entry(existing)
        return res

    def delete_monitor_symbol(self, code: str, *, dry_run: bool = False) -> dict[str, Any]:
        res = self.sync_adapter.delete_monitor_symbol(code, dry_run=dry_run)
        if not dry_run:
            self.repo.mark_alert_pool_removed(code, reason="web_delete")
        return res

    def publish_close_cards(
        self,
        run_id: str,
        *,
        trading_date: str,
        cleanup_summary: Optional[str] = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        recs = self.get_recommendations(run_id)
        pool_count = len(self.list_pool(status="active"))
        img_keys = self._resolve_thumbnail_img_keys(recs, dry_run=dry_run)
        main_card = build_main_card(
            recs,
            pool_count=pool_count,
            run_id=run_id,
            cleanup_summary=cleanup_summary,
            img_keys=img_keys,
        )

        total_recs = len(recs["confirmed_pullback"]) + len(recs["pre_breakout_watch"])
        signal_key = f"batch:{run_id}"
        should_push = total_recs > 0 and not self.repo.has_alert_dedup(
            signal_key, trading_date, "recommendation"
        )

        state = self.repo.get_feishu_delivery_state(DELIVERY_STATE_KEY)
        main_msg_id = state.get("main_message_id") if state else None
        pushed = False
        alert_msg_id: Optional[str] = None

        if should_push:
            # Send the full interactive main card directly so tapping the mobile notification
            # lands on a card with both per-stock enroll/ignore and batch enroll buttons.
            new_msg_id = self.feishu_client.send_card(
                main_card,
                idempotency_key=f"caisen_rec_{run_id}_{trading_date}",
                dry_run=dry_run,
            )
            main_msg_id = new_msg_id
            alert_msg_id = new_msg_id
            pushed = True
            if not dry_run:
                self.repo.record_alert_dedup(
                    signal_key,
                    trading_date,
                    "recommendation",
                    message_id=new_msg_id,
                )
        elif main_msg_id:
            patched = self.feishu_client.patch_card(str(main_msg_id), main_card, dry_run=dry_run)
            if not patched:
                main_msg_id = self.feishu_client.send_card(
                    main_card,
                    idempotency_key=f"caisen_main_{run_id}_{trading_date}",
                    dry_run=dry_run,
                )
        else:
            main_msg_id = self.feishu_client.send_card(
                main_card,
                idempotency_key=f"caisen_main_{run_id}_{trading_date}",
                dry_run=dry_run,
            )

        if not dry_run:
            self.repo.save_feishu_delivery_state(
                DELIVERY_STATE_KEY,
                main_message_id=str(main_msg_id),
                last_run_id=run_id,
                meta={"trading_date": trading_date},
            )

        return {
            "main_message_id": main_msg_id,
            "alert_message_id": alert_msg_id,
            "pushed": pushed,
            "total_recommendations": total_recs,
            "main_card": main_card,
        }

    def send_failure_warning(
        self,
        detail: str,
        *,
        trading_date: str,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        message = f"⚠️ Caisen 收盘流水线数据不完整或刷新失败（{trading_date}）：{detail}。请排查后再决定是否纳入提醒池。"
        signal_key = f"failure:{detail[:40]}"
        if self.repo.has_alert_dedup(signal_key, trading_date, "failure"):
            return {"sent": False, "message": message}
        msg_id = self.feishu_client.send_text(
            message,
            idempotency_key=f"caisen_fail_{trading_date}",
            dry_run=dry_run,
        )
        if not dry_run:
            self.repo.record_alert_dedup(signal_key, trading_date, "failure", message_id=msg_id)
        return {"sent": True, "message_id": msg_id, "message": message}

    def handle_feishu_callback(
        self,
        body: bytes,
        *,
        timestamp: Optional[str],
        signature: Optional[str],
    ) -> tuple[int, dict[str, Any]]:
        if not verify_feishu_callback(self.webhook_secret, timestamp, signature, body):
            return 401, {"ok": False, "error": "invalid_signature_or_timestamp"}

        try:
            payload = json.loads(body.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            return 400, {"ok": False, "error": "invalid_json"}

        operator_id = str(payload.get("operator_id") or "")
        chat_id = str(payload.get("chat_id") or "")
        if not self.owner_open_id or operator_id != self.owner_open_id:
            return 403, {"ok": False, "error": "unauthorized_operator"}
        if not self.allowed_chat_id or chat_id != self.allowed_chat_id:
            return 403, {"ok": False, "error": "unauthorized_chat"}

        event_id = str(payload.get("event_id") or "")
        action_value = payload.get("action_value") or {}
        if not isinstance(action_value, Mapping):
            return 400, {"ok": False, "error": "invalid_action_value"}

        kind = str(action_value.get("kind") or "")
        run_id = str(action_value.get("run_id") or "") or None
        code = str(action_value.get("code") or "")

        if not event_id:
            return 400, {"ok": False, "error": "missing_event_id"}

        # Never trust any price fields in action_value; only read from PostgreSQL snapshots.
        is_new = self.repo.record_callback_event_if_new(event_id, kind, operator_id, {"run_id": run_id, "code": code})
        if not is_new:
            return 200, {"ok": True, "duplicate": True}

        def _refresh_main_card_in_place() -> None:
            st = self.repo.get_feishu_delivery_state(DELIVERY_STATE_KEY)
            msg_id = st.get("main_message_id") if st else None
            target_rid = run_id or (st.get("last_run_id") if st else None) or self.resolve_latest_completed_run_id()
            if msg_id and target_rid:
                recs = self.get_recommendations(str(target_rid))
                pool_count = len(self.list_pool(status="active"))
                img_keys = self._resolve_thumbnail_img_keys(recs)
                card = build_main_card(recs, pool_count=pool_count, run_id=str(target_rid), img_keys=img_keys)
                self.feishu_client.patch_card(str(msg_id), card)

        if kind == "caisen.enroll" and code:
            try:
                entry = self.enroll_symbol(code, run_id=run_id, enrolled_via="feishu")
            except ValueError as exc:
                return 400, {"ok": False, "error": str(exc)}
            _refresh_main_card_in_place()
            return 200, {"ok": True, "duplicate": False, "entry": entry}
        if kind == "caisen.enroll_batch":
            batch = self.enroll_batch(run_id=run_id, enrolled_via="feishu")
            _refresh_main_card_in_place()
            return 200, {"ok": True, "duplicate": False, "batch": batch}
        if kind == "caisen.remove" and code:
            removed = self.remove_symbol(code, reason="feishu_button")
            _refresh_main_card_in_place()
            return 200, {"ok": True, "duplicate": False, "removed": removed}
        if kind == "caisen.ignore" and code:
            return 200, {"ok": True, "duplicate": False, "ignored": code}

        return 400, {"ok": False, "error": f"unsupported_action_kind:{kind}"}

    def has_active_full_scan(self) -> Optional[str]:
        runs, _ = self.repo.list_scan_runs(limit=10, offset=0, include_small=False)
        for run in runs:
            if run.get("status") in ("queued", "running"):
                return str(run["run_id"])
        return None
