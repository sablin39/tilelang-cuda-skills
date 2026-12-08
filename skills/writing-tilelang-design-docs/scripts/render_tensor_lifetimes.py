#!/usr/bin/env python3
"""Render reviewed tensor-lifetime evidence for a design document."""

from __future__ import annotations

import argparse
import json
import math
from html import escape
from pathlib import Path
from typing import Any


SCOPE_COLORS = {
    "global": "#2563eb",
    "shared": "#d97706",
    "shared.dyn": "#ea580c",
    "shared.barrier": "#b45309",
    "shared.cluster_barrier": "#92400e",
    "tmem": "#db2777",
    "shared.tmem": "#be185d",
    "fragment": "#7c3aed",
    "local.fragment": "#6d28d9",
    "local.reducer": "#0d9488",
    "local": "#059669",
    "local.var": "#16a34a",
}
SCOPE_ORDER = {
    "global": 0,
    "shared": 1,
    "shared.dyn": 2,
    "shared.barrier": 3,
    "shared.cluster_barrier": 4,
    "tmem": 5,
    "shared.tmem": 6,
    "fragment": 7,
    "local.fragment": 8,
    "local.reducer": 9,
    "local": 10,
    "local.var": 11,
}
ACCESS_COLORS = {
    "read": "#0ea5e9",
    "write": "#ef4444",
    "wait": "#111827",
    "barrier": "#f59e0b",
    "other": "#64748b",
}
CANONICAL_ACCESS_ORDER = ("read", "write", "wait", "barrier", "other")
AXIS_KINDS = {"compiler-event", "source-order", "runtime"}


def _scope_color(scope: str) -> str:
    if scope in SCOPE_COLORS:
        return SCOPE_COLORS[scope]
    prefix = scope.split(".", 1)[0]
    return SCOPE_COLORS.get(prefix, "#64748b")


def _scope_order(scope: str) -> int:
    if scope in SCOPE_ORDER:
        return SCOPE_ORDER[scope]
    prefix = scope.split(".", 1)[0]
    if prefix in SCOPE_ORDER:
        return SCOPE_ORDER[prefix]
    return 99


def _number(value: Any, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{label} must be a number")
    result = float(value)
    if not math.isfinite(result):
        raise ValueError(f"{label} must be finite")
    return result


def _text(value: Any, label: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value.strip()


def _format_number(value: float) -> str:
    return f"{value:.4g}"


def _load(path: Path) -> tuple[dict[str, Any], list[dict[str, Any]], list[dict[str, Any]]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("top-level JSON value must be an object")

    axis = data.get("axis")
    if not isinstance(axis, dict):
        raise ValueError("axis must be an object")
    kind = _text(axis.get("kind"), "axis.kind")
    if kind not in AXIS_KINDS:
        raise ValueError(f"axis.kind must be one of {sorted(AXIS_KINDS)}")
    _text(axis.get("label"), "axis.label")

    raw_buffers = data.get("buffers")
    if not isinstance(raw_buffers, list) or not raw_buffers:
        raise ValueError("buffers must be a nonempty list")

    buffers: list[dict[str, Any]] = []
    for index, raw in enumerate(raw_buffers):
        if not isinstance(raw, dict):
            raise ValueError(f"buffers[{index}] must be an object")
        item = dict(raw)
        item["name"] = _text(item.get("name"), f"buffers[{index}].name")
        item["scope"] = _text(item.get("scope"), f"buffers[{index}].scope").lower()
        item["start"] = _number(item.get("start"), f"buffers[{index}].start")
        item["end"] = _number(item.get("end"), f"buffers[{index}].end")
        if item["end"] < item["start"]:
            raise ValueError(f"buffers[{index}].end precedes start")
        accesses = item.get("accesses", [])
        if not isinstance(accesses, list):
            raise ValueError(f"buffers[{index}].accesses must be a list")
        normalized_accesses = []
        for access_index, access in enumerate(accesses):
            if not isinstance(access, dict):
                raise ValueError(f"buffers[{index}].accesses[{access_index}] must be an object")
            at = _number(access.get("at"), f"buffers[{index}].accesses[{access_index}].at")
            access_kind = _text(
                access.get("kind", "other"),
                f"buffers[{index}].accesses[{access_index}].kind",
            ).lower()
            normalized_accesses.append({"at": at, "kind": access_kind})
        item["accesses"] = normalized_accesses
        buffers.append(item)

    raw_events = data.get("events", [])
    if not isinstance(raw_events, list):
        raise ValueError("events must be a list")
    events = []
    for index, raw in enumerate(raw_events):
        if not isinstance(raw, dict):
            raise ValueError(f"events[{index}] must be an object")
        events.append(
            {
                "at": _number(raw.get("at"), f"events[{index}].at"),
                "label": _text(raw.get("label"), f"events[{index}].label"),
            }
        )

    return data, buffers, events


def _layout_legend(
    used_scopes: list[str],
    used_access_kinds: list[str],
    width: int,
) -> tuple[list[tuple[str, str, str, float, int]], int]:
    """Pack dynamic scope and access legend items into wrapped rows."""
    entries: list[tuple[str, str, str, float, int]] = []
    min_x = 36.0
    max_x = float(width - 36)
    cursor_x = min_x
    row_idx = 0

    for scope in used_scopes:
        item_width = 24.0 + max(52.0, len(scope) * 7.6) + 18.0
        if cursor_x > min_x and cursor_x + item_width > max_x:
            row_idx += 1
            cursor_x = min_x
        entries.append(("scope", scope, _scope_color(scope), cursor_x, row_idx))
        cursor_x += item_width

    for kind in used_access_kinds:
        item_width = 22.0 + max(44.0, len(kind) * 7.6) + 18.0
        if cursor_x > min_x and cursor_x + item_width > max_x:
            row_idx += 1
            cursor_x = min_x
        color = ACCESS_COLORS.get(kind, ACCESS_COLORS["other"])
        entries.append(("access", kind, color, cursor_x, row_idx))
        cursor_x += item_width

    return entries, row_idx + 1


def _render(data: dict[str, Any], buffers: list[dict[str, Any]], events: list[dict[str, Any]]) -> str:
    axis = data["axis"]
    values = [value for item in buffers for value in (item["start"], item["end"])]
    values.extend(event["at"] for event in events)
    values.extend(access["at"] for item in buffers for access in item["accesses"])
    axis_min = _number(axis.get("min", min(values)), "axis.min")
    axis_max = _number(axis.get("max", max(values)), "axis.max")
    if axis_max <= axis_min:
        raise ValueError("axis.max must be greater than axis.min")
    for value in values:
        if value < axis_min or value > axis_max:
            raise ValueError(f"event position {value:g} lies outside the axis range")

    indexed = list(enumerate(buffers))
    indexed.sort(key=lambda pair: (_scope_order(pair[1]["scope"]), pair[0]))
    ordered = [item for _, item in indexed]

    used_scopes = list(dict.fromkeys(item["scope"] for item in ordered))
    seen_access_kinds = {
        access["kind"] if access["kind"] in ACCESS_COLORS else "other"
        for item in ordered
        for access in item["accesses"]
    }
    used_access_kinds = [kind for kind in CANONICAL_ACCESS_ORDER if kind in seen_access_kinds]

    width = 1440
    left = 340
    right = 50
    top = 145
    row_height = 52
    plot_width = width - left - right
    legend_entries, legend_rows = _layout_legend(used_scopes, used_access_kinds, width)
    legend_row_height = 24
    axis_y = top + row_height * len(ordered) + 34
    legend_top_y = axis_y + 56
    height = legend_top_y + (legend_rows - 1) * legend_row_height + 24

    def x(value: float) -> float:
        return left + (value - axis_min) / (axis_max - axis_min) * plot_width

    title = escape(str(data.get("title", "Tensor lifetime view")))
    subtitle = escape(str(data.get("subtitle", "")))
    axis_label = escape(str(axis["label"]))
    end_semantics = escape(str(axis.get("end_semantics", "unspecified")))
    axis_kind = escape(str(axis["kind"]))

    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width} {height}" role="img">',
        f"<title>{title}</title>",
        "<style>",
        "text { font-family: ui-sans-serif, system-ui, sans-serif; fill: #172033; }",
        ".title { font-size: 26px; font-weight: 700; }",
        ".subtitle { font-size: 14px; fill: #526176; }",
        ".axis { font-size: 12px; fill: #526176; }",
        ".label { font-size: 14px; font-weight: 600; }",
        ".detail { font-size: 11px; fill: #526176; }",
        ".event { stroke: #94a3b8; stroke-width: 1; stroke-dasharray: 4 4; }",
        "</style>",
        '<rect width="100%" height="100%" fill="#ffffff"/>',
        f'<text x="36" y="42" class="title">{title}</text>',
    ]
    if subtitle:
        lines.append(f'<text x="36" y="68" class="subtitle">{subtitle}</text>')
    lines.append(
        f'<text x="36" y="96" class="subtitle">Evidence axis: {axis_kind} · end: {end_semantics}</text>'
    )

    for tick in range(6):
        value = axis_min + (axis_max - axis_min) * tick / 5
        tick_x = x(value)
        lines.extend(
            [
                f'<line x1="{tick_x:.2f}" y1="{top - 12}" x2="{tick_x:.2f}" y2="{axis_y}" stroke="#e2e8f0"/>',
                f'<text x="{tick_x:.2f}" y="{top - 22}" text-anchor="middle" class="axis">{escape(_format_number(value))}</text>',
            ]
        )

    for event in events:
        event_x = x(event["at"])
        lines.extend(
            [
                f'<line x1="{event_x:.2f}" y1="{top - 7}" x2="{event_x:.2f}" y2="{axis_y}" class="event"/>',
                f'<text x="{event_x + 4:.2f}" y="{top - 42}" class="axis" transform="rotate(-20 {event_x + 4:.2f} {top - 42})">{escape(event["label"])}</text>',
            ]
        )

    previous_scope = None
    for row, item in enumerate(ordered):
        y = top + row * row_height
        scope = item["scope"]
        color = _scope_color(scope)
        if scope != previous_scope:
            if row:
                lines.append(
                    f'<line x1="36" y1="{y - 4}" x2="{width - 36}" y2="{y - 4}" stroke="#cbd5e1" stroke-width="1.5"/>'
                )
            lines.append(
                f'<text x="36" y="{y + 18}" class="axis" text-transform="uppercase">{escape(scope.upper())}</text>'
            )
            previous_scope = scope

        name = escape(item["name"])
        interval = escape(str(item.get("interval", "interval")))
        details = [interval]
        if "offset_bytes" in item:
            details.append(f'offset {item["offset_bytes"]} B')
        if "size_bytes" in item:
            details.append(f'{item["size_bytes"]} B')
        note = str(item.get("note", ""))
        tooltip = escape(" · ".join([item["name"], *details, note] if note else [item["name"], *details]))
        start_x = x(item["start"])
        end_x = x(item["end"])
        bar_width = max(3.0, end_x - start_x)
        dash = ' stroke-dasharray="6 4"' if item.get("uncertain", False) else ""

        lines.extend(
            [
                f'<rect x="36" y="{y + 23}" width="{width - 72}" height="28" rx="6" fill="#f8fafc"/>',
                f'<rect x="42" y="{y + 29}" width="5" height="16" rx="2" fill="{color}"/>',
                f'<text x="54" y="{y + 41}" class="label">{name}</text>',
                f'<text x="{left - 12}" y="{y + 41}" text-anchor="end" class="detail">{escape(" · ".join(details))}</text>',
                f'<g><title>{tooltip}</title><rect x="{start_x:.2f}" y="{y + 28}" width="{bar_width:.2f}" height="18" rx="5" fill="{color}" fill-opacity="0.82" stroke="{color}" stroke-width="2"{dash}/></g>',
                f'<text x="{start_x:.2f}" y="{y + 22}" text-anchor="middle" class="axis">{escape(_format_number(item["start"]))}</text>',
                f'<text x="{end_x:.2f}" y="{y + 22}" text-anchor="middle" class="axis">{escape(_format_number(item["end"]))}</text>',
            ]
        )
        for access in item["accesses"]:
            access_x = x(access["at"])
            access_kind = access["kind"]
            access_color = ACCESS_COLORS.get(access_kind, ACCESS_COLORS["other"])
            lines.append(
                f'<g><title>{escape(access_kind)} at {escape(_format_number(access["at"]))}</title><circle cx="{access_x:.2f}" cy="{y + 37}" r="5" fill="{access_color}" stroke="#ffffff" stroke-width="1.5"/></g>'
            )

    lines.extend(
        [
            f'<line x1="{left}" y1="{axis_y}" x2="{width - right}" y2="{axis_y}" stroke="#334155" stroke-width="1.5"/>',
            f'<text x="{left + plot_width / 2:.2f}" y="{axis_y + 28}" text-anchor="middle" class="label">{axis_label}</text>',
        ]
    )

    for entry_type, label, color, lx, lrow in legend_entries:
        ly = legend_top_y + lrow * legend_row_height
        if entry_type == "scope":
            lines.extend(
                [
                    f'<rect x="{lx:.2f}" y="{ly - 12}" width="14" height="14" rx="3" fill="{color}"/>',
                    f'<text x="{lx + 20:.2f}" y="{ly}" class="axis">{escape(label)}</text>',
                ]
            )
        else:
            lines.extend(
                [
                    f'<circle cx="{lx + 7:.2f}" cy="{ly - 5}" r="5" fill="{color}"/>',
                    f'<text x="{lx + 18:.2f}" y="{ly}" class="axis">{escape(label)}</text>',
                ]
            )

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="JSON file containing lifetime evidence")
    parser.add_argument("-o", "--output", type=Path, required=True, help="destination SVG path")
    args = parser.parse_args()

    data, buffers, events = _load(args.input)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(_render(data, buffers, events), encoding="utf-8")
    print(args.output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
