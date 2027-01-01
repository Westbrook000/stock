"""Deterministic lightweight structural thumbnail renderer (PNG) and neckline drawing summary."""

from __future__ import annotations

import io
import math
from typing import Any, Mapping, Optional, Sequence

from PIL import Image, ImageDraw

WIDTH = 640
HEIGHT = 220
SCALE = 2  # Supersample 2x for crisp anti-aliased lines

BG_COLOR = (248, 250, 252)        # #f8fafc
GRID_COLOR = (226, 232, 240)      # #e2e8f0
CLOSE_COLOR = (51, 65, 85)        # #334155
NECKLINE_COLOR = (217, 119, 6)    # #d97706
ANCHOR_COLOR = (180, 83, 9)       # #b45309
EVENT_COLOR = (15, 118, 110)      # #0f766e


def _finite_float(val: Any) -> Optional[float]:
    if val is None or isinstance(val, bool):
        return None
    try:
        num = float(val)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def _map_points(
    points: Sequence[Any],
    *,
    w: int,
    h: int,
    pad_x: int,
    pad_y: int,
) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    inner_w = float(w - 2 * pad_x)
    inner_h = float(h - 2 * pad_y)
    for pt in points:
        if not isinstance(pt, (list, tuple)) or len(pt) < 2:
            continue
        x_val = _finite_float(pt[0])
        y_val = _finite_float(pt[1])
        if x_val is None or y_val is None:
            continue
        px = pad_x + (max(0.0, min(255.0, x_val)) / 255.0) * inner_w
        py = pad_y + ((255.0 - max(0.0, min(255.0, y_val))) / 255.0) * inner_h
        out.append((px, py))
    return out


def render_thumbnail_png(thumbnail: Mapping[str, Any]) -> bytes:
    """Render normalized pattern_thumbnail geometry to a deterministic 640x220 PNG."""
    w = WIDTH * SCALE
    h = HEIGHT * SCALE
    pad_x = 28 * SCALE
    pad_y = 20 * SCALE

    img = Image.new("RGB", (w, h), BG_COLOR)
    draw = ImageDraw.Draw(img)

    # Subtle horizontal gridlines
    for frac in (0.25, 0.5, 0.75):
        gy = int(pad_y + (h - 2 * pad_y) * frac)
        draw.line([(pad_x, gy), (w - pad_x, gy)], fill=GRID_COLOR, width=SCALE)

    # Close polyline
    close_pts = _map_points(thumbnail.get("close") or [], w=w, h=h, pad_x=pad_x, pad_y=pad_y)
    if len(close_pts) >= 2:
        draw.line(close_pts, fill=CLOSE_COLOR, width=2 * SCALE, joint="curve")

    # Neckline / boundary lines
    for line in thumbnail.get("lines") or []:
        if not isinstance(line, (list, tuple)):
            continue
        line_pts = _map_points(line, w=w, h=h, pad_x=pad_x, pad_y=pad_y)
        if len(line_pts) >= 2:
            draw.line(line_pts, fill=NECKLINE_COLOR, width=3 * SCALE)

    # Independent touch anchors
    r_anchor = 4 * SCALE
    for px, py in _map_points(thumbnail.get("anchors") or [], w=w, h=h, pad_x=pad_x, pad_y=pad_y):
        draw.ellipse(
            [px - r_anchor, py - r_anchor, px + r_anchor, py + r_anchor],
            fill=ANCHOR_COLOR,
            outline=BG_COLOR,
            width=SCALE,
        )

    # Confirmation / breakdown events
    r_event = 5 * SCALE
    for px, py in _map_points(thumbnail.get("events") or [], w=w, h=h, pad_x=pad_x, pad_y=pad_y):
        draw.ellipse(
            [px - r_event, py - r_event, px + r_event, py + r_event],
            fill=EVENT_COLOR,
            outline=BG_COLOR,
            width=SCALE,
        )

    final = img.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    final.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def _fmt_short_date(raw: Any) -> str:
    text = str(raw or "")[:10]
    if len(text) == 10 and text[4] == "-" and text[7] == "-":
        return text[2:]
    return text


def _fmt_anchor_price(val: Any) -> Optional[str]:
    num = _finite_float(val)
    if num is None:
        return None
    return f"{num:.3f}" if num < 10 else f"{num:.2f}"


def format_neckline_drawing_summary(geometry: Mapping[str, Any] | None) -> Optional[str]:
    """Build a concise one-line description of how the neckline was drawn."""
    if not isinstance(geometry, Mapping):
        return None
    parts: list[str] = []
    anchors_raw = geometry.get("neckline_anchors")
    if isinstance(anchors_raw, Sequence) and not isinstance(anchors_raw, (str, bytes)):
        valid: list[tuple[str, str]] = []
        for item in anchors_raw:
            if not isinstance(item, Mapping):
                continue
            d_str = _fmt_short_date(item.get("date"))
            p_str = _fmt_anchor_price(item.get("price"))
            if d_str and p_str:
                valid.append((d_str, p_str))
        if len(valid) >= 2:
            first_d, first_p = valid[0]
            last_d, last_p = valid[-1]
            parts.append(f"颈线：{first_d}({first_p}) → {last_d}({last_p})")
        elif len(valid) == 1:
            parts.append(f"颈线锚点：{valid[0][0]}({valid[0][1]})")
    bottom_str = _fmt_anchor_price(geometry.get("structure_bottom_price"))
    if bottom_str:
        parts.append(f"底 {bottom_str}")
    return " · ".join(parts) if parts else None
