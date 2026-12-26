"""CAD Repair Studio: zero-dependency local web app and JSON API over the CAD kernel and verifier.

Run with python -m agentic_cad.studio [--port 8765]. The server binds to
127.0.0.1 by default and serves one self-contained HTML page plus a small JSON
API. Request handlers are exposed as pure functions (:func: dispatch) so they
can be exercised without opening a socket.

Uploaded STEP and JSON content is only ever parsed as text; nothing uploaded is
executed or written to disk.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib import resources
from typing import Any, Mapping
from urllib.parse import parse_qs, urlsplit

from agentic_cad.cad_kernel import (
    PART_FAMILIES,
    HoleFeature,
    PartSpec,
    analytical_properties,
    generate_build123d_script,
)
from agentic_cad.eval_suite import build_benchmark_tasks, repair_step_once
from agentic_cad.step_ap214 import export_step_ap214
from agentic_cad.verifier import VerificationResult, verify_step_against_spec

MAX_BODY_BYTES = 2 * 1024 * 1024
MAX_HOLES = 64
MAX_REPAIRS_LIMIT = 10
DEFAULT_MAX_REPAIRS = 3
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8765

CHECK_ORDER = ("schema_valid", "bbox_match", "volume_match", "hole_match", "dfm_clearance_ok")
CHECK_WEIGHTS = {
    "schema_valid": 0.15,
    "bbox_match": 0.25,
    "volume_match": 0.20,
    "hole_match": 0.20,
    "dfm_clearance_ok": 0.20,
}

FAMILY_DESCRIPTIONS = {
    "flanged_plate": "Solid plate L x W x H with through-holes along Z.",
    "l_bracket": "Two orthogonal legs of thickness t inside the L x W x H envelope.",
    "stepped_shaft": "Two coaxial cylindrical steps along X (diameter W, then 0.7 W).",
    "clevis_lug": "Base block (40% L) plus two ears of thickness t separated by a slot.",
    "ribbed_housing": "Open box with wall thickness t on four sides and the floor.",
}


class StudioError(Exception):
    """Client-facing error with an HTTP status code and a readable message."""

    def __init__(self, message: str, status: int = 400) -> None:
        super().__init__(message)
        self.message = message
        self.status = status


@dataclass(frozen=True)
class Response:
    """A fully buffered HTTP response."""

    status: int
    body: bytes
    content_type: str = "application/json; charset=utf-8"
    headers: tuple[tuple[str, str], ...] = ()


# ---------------------------------------------------------------------------
# Input parsing and validation
# ---------------------------------------------------------------------------


def _number(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise StudioError(f"{name} must be a number")
    val = float(value)
    if not math.isfinite(val):
        raise StudioError(f"{name} must be finite")
    if abs(val) > 1.0e6:
        raise StudioError(f"{name} is out of range (|value| <= 1e6 mm)")
    return val


def spec_from_dict(raw: Any, label: str = "spec") -> PartSpec:
    """Build a validated PartSpec from a JSON object, with clear errors."""
    if not isinstance(raw, Mapping):
        raise StudioError(f"{label} must be a JSON object")
    missing = [k for k in ("family", "length_mm", "width_mm", "height_mm") if k not in raw]
    if missing:
        raise StudioError(f"{label} is missing required field(s): {', '.join(missing)}")
    family = raw["family"]
    if not isinstance(family, str) or family not in PART_FAMILIES:
        raise StudioError(f"{label}.family must be one of: {', '.join(PART_FAMILIES)}")
    part_id = raw.get("part_id", "USER-PART")
    if not isinstance(part_id, str) or not part_id.strip():
        raise StudioError(f"{label}.part_id must be a non-empty string")
    if len(part_id) > 64:
        raise StudioError(f"{label}.part_id must be at most 64 characters")

    holes_raw = raw.get("holes") or []
    if not isinstance(holes_raw, list):
        raise StudioError(f"{label}.holes must be a list")
    if len(holes_raw) > MAX_HOLES:
        raise StudioError(f"{label}.holes supports at most {MAX_HOLES} holes")
    holes: list[HoleFeature] = []
    for idx, h in enumerate(holes_raw):
        if not isinstance(h, Mapping):
            raise StudioError(f"{label}.holes[{idx}] must be an object")
        for key in ("x_mm", "y_mm", "diameter_mm"):
            if key not in h:
                raise StudioError(f"{label}.holes[{idx}] is missing {key}")
        holes.append(
            HoleFeature(
                x_mm=_number(h["x_mm"], f"{label}.holes[{idx}].x_mm"),
                y_mm=_number(h["y_mm"], f"{label}.holes[{idx}].y_mm"),
                diameter_mm=_number(h["diameter_mm"], f"{label}.holes[{idx}].diameter_mm"),
            )
        )

    spec = PartSpec(
        part_id=part_id.strip(),
        family=family,
        length_mm=_number(raw["length_mm"], f"{label}.length_mm"),
        width_mm=_number(raw["width_mm"], f"{label}.width_mm"),
        height_mm=_number(raw["height_mm"], f"{label}.height_mm"),
        wall_thickness_mm=_number(raw.get("wall_thickness_mm", 4.0), f"{label}.wall_thickness_mm"),
        fillet_radius_mm=_number(raw.get("fillet_radius_mm", 0.0), f"{label}.fillet_radius_mm"),
        holes=tuple(holes),
    )
    errors = spec.validate()
    if errors:
        raise StudioError(f"{label} is invalid: " + "; ".join(errors))
    return spec


def spec_to_dict(spec: PartSpec) -> dict[str, Any]:
    return {
        "part_id": spec.part_id,
        "family": spec.family,
        "length_mm": spec.length_mm,
        "width_mm": spec.width_mm,
        "height_mm": spec.height_mm,
        "wall_thickness_mm": spec.wall_thickness_mm,
        "fillet_radius_mm": spec.fillet_radius_mm,
        "holes": [
            {"x_mm": h.x_mm, "y_mm": h.y_mm, "diameter_mm": h.diameter_mm} for h in spec.holes
        ],
    }


def _parse_json_body(body: bytes) -> dict[str, Any]:
    limit_mb = MAX_BODY_BYTES // (1024 * 1024)
    if len(body) > MAX_BODY_BYTES:
        raise StudioError(f"request body exceeds the {limit_mb} MB limit", 413)
    if not body.strip():
        raise StudioError("request body is empty; expected a JSON object")
    try:
        text = body.decode("utf-8")
    except UnicodeDecodeError:
        raise StudioError("request body is not valid UTF-8") from None
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise StudioError(
            f"request body is not valid JSON: {exc.msg} (line {exc.lineno}, column {exc.colno})"
        ) from None
    except RecursionError:
        raise StudioError("request JSON is nested too deeply") from None
    if not isinstance(data, dict):
        raise StudioError("request body must be a JSON object")
    return data


def _step_text_from(data: Mapping[str, Any]) -> str:
    step = data.get("step_text")
    if not isinstance(step, str):
        raise StudioError("step_text must be a string containing STEP AP214 text")
    if not step.strip():
        raise StudioError("step_text is empty")
    return step


def _tolerances(data: Mapping[str, Any]) -> dict[str, float]:
    out: dict[str, float] = {}
    for key, default in (("bbox_tol_mm", 0.25), ("volume_rel_tol", 0.02)):
        if data.get(key) is not None:
            val = _number(data[key], key)
            if val < 0:
                raise StudioError(f"{key} must be >= 0")
            out[key] = val
        else:
            out[key] = default
    return out


# ---------------------------------------------------------------------------
# Benchmark tasks and repair loop
# ---------------------------------------------------------------------------


def get_task(task_id: Any) -> dict[str, Any]:
    """Look up a benchmark task by part id (PART-0NN) or task id (CAD-0NN)."""
    if not isinstance(task_id, str):
        raise StudioError("task_id must be a string such as PART-007")
    wanted = task_id.strip().upper()
    for task in build_benchmark_tasks():
        if wanted in (task["task_id"], task["target"].part_id):
            return task
    raise StudioError(f"unknown task_id {task_id!r}; expected PART-001..PART-024", 404)


def list_tasks() -> list[dict[str, Any]]:
    return [
        {
            "part_id": t["target"].part_id,
            "task_id": t["task_id"],
            "tier": t["tier"],
            "family": t["family"],
            "injected_fault": t["injected_fault"],
            "target": spec_to_dict(t["target"]),
            "initial_draft": spec_to_dict(t["initial_draft"]),
        }
        for t in build_benchmark_tasks()
    ]


def _describe_repair(before: PartSpec, after: PartSpec, verdict: VerificationResult) -> str:
    failed = [k for k in CHECK_ORDER if not verdict.checks[k]]
    changes: list[str] = []
    for name in ("length_mm", "width_mm", "height_mm", "wall_thickness_mm", "fillet_radius_mm"):
        a, b = getattr(before, name), getattr(after, name)
        if a != b:
            changes.append(f"{name} {a:g} -> {b:g}")
    if before.holes != after.holes:
        changes.append(f"holes updated ({len(before.holes)} -> {len(after.holes)} feature(s))")
    trigger = failed[0] if failed else "none"
    detail = "; ".join(changes) if changes else "no parameter change"
    return f"repair triggered by failed {trigger}: {detail}"


def repair_trace(
    candidate: PartSpec,
    target: PartSpec,
    max_repairs: int = DEFAULT_MAX_REPAIRS,
) -> list[dict[str, Any]]:
    """Replay the eval-suite repair loop and record every verified iteration.

    Mirrors eval_suite.run_evaluation: verify the candidate, stop when it
    passes, otherwise apply repair_step_once; at most max_repairs repairs are
    applied, so the trace holds at most max_repairs + 1 steps.
    """
    steps: list[dict[str, Any]] = []
    cand = candidate
    for iteration in range(max_repairs + 1):
        verdict = verify_step_against_spec(export_step_ap214(cand), target)
        entry: dict[str, Any] = {
            "iteration": iteration,
            "candidate": spec_to_dict(cand),
            "properties": analytical_properties(cand),
            "svg": render_svg(cand, target),
            "passed": verdict.passed,
            "reward": verdict.reward,
            "checks": {k: bool(verdict.checks[k]) for k in CHECK_ORDER},
            "diagnostics": list(verdict.diagnostics),
            "action": None,
        }
        steps.append(entry)
        if verdict.passed or iteration == max_repairs:
            break
        repaired = repair_step_once(cand, target, verdict)
        entry["action"] = _describe_repair(cand, repaired, verdict)
        cand = repaired
    return steps


def _max_repairs(data: Mapping[str, Any]) -> int:
    raw = data.get("max_repairs", DEFAULT_MAX_REPAIRS)
    if isinstance(raw, bool) or not isinstance(raw, int):
        raise StudioError("max_repairs must be an integer")
    if not 0 <= raw <= MAX_REPAIRS_LIMIT:
        raise StudioError(f"max_repairs must be between 0 and {MAX_REPAIRS_LIMIT}")
    return raw


# ---------------------------------------------------------------------------
# Verification helpers
# ---------------------------------------------------------------------------


def _safe_verify(step_text: str, target: PartSpec, tol: Mapping[str, float]) -> VerificationResult:
    try:
        return verify_step_against_spec(step_text, target, **tol)
    except (ValueError, OverflowError) as exc:
        raise StudioError(f"STEP text could not be parsed: {exc}") from None


def _result_dict(res: VerificationResult) -> dict[str, Any]:
    return {
        "passed": res.passed,
        "reward": res.reward,
        "checks": {k: bool(res.checks[k]) for k in CHECK_ORDER},
        "check_weights": dict(CHECK_WEIGHTS),
        "diagnostics": list(res.diagnostics),
        "parsed": res.parsed,
    }


def _step_warnings(step_text: str, parsed: Mapping[str, Any]) -> list[str]:
    warnings: list[str] = []
    if not parsed.get("schema_valid"):
        warnings.append(
            "not recognised as ISO-10303-21: expected a file starting with 'ISO-10303-21;', "
            "containing HEADER; and DATA; sections, and ending with 'END-ISO-10303-21;'"
        )
    elif "AUTOMOTIVE_DESIGN" not in step_text.upper():
        warnings.append("FILE_SCHEMA does not mention AUTOMOTIVE_DESIGN (AP214)")
    if parsed.get("analytical_volume_mm3") is None:
        warnings.append(
            "no ANALYTICAL_VOLUME_MM3 metadata comment found, so the volume check cannot pass "
            "(files from this generator embed it as /* ANALYTICAL_VOLUME_MM3=... */)"
        )
    if parsed.get("wall_thickness_mm") is None:
        warnings.append(
            "no WALL_THICKNESS_MM metadata comment found, so the DFM wall check cannot pass"
        )
    return warnings


def build_report(
    step_text: str,
    target: PartSpec,
    res: VerificationResult,
    candidate: PartSpec | None = None,
) -> dict[str, Any]:
    report: dict[str, Any] = {
        "schema": "agentic_cad.studio_review_report.v1",
        "target_spec": spec_to_dict(target),
        "target_properties": analytical_properties(target),
        "verification": _result_dict(res),
        "warnings": _step_warnings(step_text, res.parsed),
        "step_bytes": len(step_text.encode("utf-8")),
    }
    if candidate is not None:
        report["candidate_spec"] = spec_to_dict(candidate)
        report["candidate_properties"] = analytical_properties(candidate)
    report["limitations"] = [
        "Synthetic parametric parts and an analytic kernel; not a general STEP B-Rep checker.",
        "Volume and wall thickness are read from metadata comments written by this generator.",
    ]
    return report


# ---------------------------------------------------------------------------
# Server-side SVG: front (X-Z) and top (X-Y) orthographic views
# ---------------------------------------------------------------------------

_SVG_W = 920
_SVG_H = 440
_VIEW_W = 380.0
_VIEW_H = 300.0


class _View:
    """Maps model coordinates (u, v), with v pointing up, into an SVG viewport."""

    def __init__(
        self,
        ox: float,
        oy: float,
        u_range: tuple[float, float],
        v_range: tuple[float, float],
        scale: float,
    ) -> None:
        self.ox = ox
        self.oy = oy
        self.u0 = u_range[0]
        self.v1 = v_range[1]
        self.s = scale
        self.dx = (_VIEW_W - (u_range[1] - u_range[0]) * scale) / 2.0
        self.dy = (_VIEW_H - (v_range[1] - v_range[0]) * scale) / 2.0

    def x(self, u: float) -> float:
        return self.ox + self.dx + (u - self.u0) * self.s

    def y(self, v: float) -> float:
        return self.oy + self.dy + (self.v1 - v) * self.s

    def rect(self, u0: float, v0: float, u1: float, v1: float, cls: str) -> str:
        x, y = self.x(min(u0, u1)), self.y(max(v0, v1))
        w, h = abs(u1 - u0) * self.s, abs(v1 - v0) * self.s
        return f'<rect class="{cls}" x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}"/>'

    def poly(self, pts: list[tuple[float, float]], cls: str) -> str:
        coords = " ".join(f"{self.x(u):.2f},{self.y(v):.2f}" for u, v in pts)
        return f'<polygon class="{cls}" points="{coords}"/>'

    def line(self, u0: float, v0: float, u1: float, v1: float, cls: str) -> str:
        return (
            f'<line class="{cls}" x1="{self.x(u0):.2f}" y1="{self.y(v0):.2f}" '
            f'x2="{self.x(u1):.2f}" y2="{self.y(v1):.2f}"/>'
        )

    def circle(self, u: float, v: float, r: float, cls: str) -> str:
        return (
            f'<circle class="{cls}" cx="{self.x(u):.2f}" cy="{self.y(v):.2f}" '
            f'r="{max(r * self.s, 0.5):.2f}"/>'
        )

    def text(self, u: float, v: float, label: str, cls: str, dy: float = 0.0) -> str:
        return (
            f'<text class="{cls}" x="{self.x(u):.2f}" y="{self.y(v) + dy:.2f}" '
            f'text-anchor="middle">{escape(label)}</text>'
        )


def _family_shapes(spec: PartSpec) -> dict[str, list[tuple]]:
    """Analytic outlines per view, as primitives in model millimetres.

    Primitives: ("rect", u0, v0, u1, v1, cls), ("poly", [(u, v), ...], cls) and
    ("line", u0, v0, u1, v1, cls). The geometry follows the volume model in
    cad_kernel.analytical_properties for each family.
    """
    L, W, H, t = spec.length_mm, spec.width_mm, spec.height_mm, spec.wall_thickness_mm
    front: list[tuple] = []
    top: list[tuple] = []
    fam = spec.family
    if fam == "l_bracket":
        leg_h, leg_l = min(t, H), min(t, L)
        front.append(("poly", [(0, 0), (L, 0), (L, leg_h), (leg_l, leg_h), (leg_l, H), (0, H)], "solid"))
        top.append(("rect", 0, 0, L, W, "solid"))
        top.append(("rect", 0, 0, leg_l, W, "rib"))
    elif fam == "stepped_shaft":
        zc, yc = H / 2.0, W / 2.0
        r1, r2 = W / 2.0, 0.7 * W / 2.0
        front.append(("rect", 0, zc - r1, 0.6 * L, zc + r1, "solid"))
        front.append(("rect", 0.6 * L, zc - r2, L, zc + r2, "solid"))
        front.append(("line", 0, zc, L, zc, "center"))
        top.append(("rect", 0, yc - r1, 0.6 * L, yc + r1, "solid"))
        top.append(("rect", 0.6 * L, yc - r2, L, yc + r2, "solid"))
        top.append(("line", 0, yc, L, yc, "center"))
    elif fam == "clevis_lug":
        ear_t = min(t, W / 3.0)
        front.append(("rect", 0, 0, L, H, "solid"))
        top.append(("rect", 0, 0, 0.4 * L, W, "solid"))
        top.append(("rect", 0.4 * L, 0, L, ear_t, "solid"))
        top.append(("rect", 0.4 * L, W - ear_t, L, W, "solid"))
        top.append(("rect", 0.4 * L, ear_t, L, W - ear_t, "cut"))
    elif fam == "ribbed_housing":
        front.append(("rect", 0, 0, L, H, "solid"))
        if L - 2.0 * t > 0 and H - t > 0:
            front.append(("rect", t, t, L - t, H, "cut"))
        top.append(("rect", 0, 0, L, W, "solid"))
        if L - 2.0 * t > 0 and W - 2.0 * t > 0:
            top.append(("rect", t, t, L - t, W - t, "cut"))
    else:  # flanged_plate
        front.append(("rect", 0, 0, L, H, "solid"))
        top.append(("rect", 0, 0, L, W, "solid"))
    return {"front": front, "top": top}


def _hole_span_z(spec: PartSpec) -> tuple[float, float]:
    """Vertical span of the holes in the front view, following the kernel's hole depth."""
    H, t = spec.height_mm, spec.wall_thickness_mm
    if spec.family in ("l_bracket", "ribbed_housing"):
        return 0.0, min(t, H)
    return 0.0, H


def _padded(lo: float, hi: float, values: list[float]) -> tuple[float, float]:
    lo = min([lo] + values)
    hi = max([hi] + values)
    span = max(hi - lo, 1e-6)
    return lo - 0.24 * span, hi + 0.08 * span


_SVG_STYLE = (
    "<style>"
    ".solid{fill:#dbe7f5;stroke:#1f3b63;stroke-width:1.6}"
    ".rib{fill:#c3d5ec;stroke:#1f3b63;stroke-width:1}"
    ".cut{fill:#ffffff;stroke:#1f3b63;stroke-width:1.2}"
    ".center{stroke:#8a94a6;stroke-width:1;stroke-dasharray:10 3 2 3}"
    ".hole{fill:#ffffff;stroke:#b42318;stroke-width:1.5}"
    ".hhole{stroke:#b42318;stroke-width:1;stroke-dasharray:4 3;fill:none}"
    ".bad{stroke:#b42318;stroke-width:2.6}"
    ".tgt{fill:none;stroke:#0f8a4b;stroke-width:1.4;stroke-dasharray:6 4}"
    ".env{fill:none;stroke:#9aa5b5;stroke-width:1;stroke-dasharray:2 3}"
    ".dim{stroke:#475467;stroke-width:1}"
    ".lbl{font:12px ui-sans-serif,system-ui,sans-serif;fill:#1d2939}"
    ".ttl{font:600 14px ui-sans-serif,system-ui,sans-serif;fill:#1d2939}"
    ".small{font:11px ui-sans-serif,system-ui,sans-serif;fill:#475467}"
    "</style>"
)


def render_svg(spec: PartSpec, target: PartSpec | None = None) -> str:
    """Render front and top orthographic views of a spec as a standalone SVG document.

    When a target is given, its envelope and hole positions are overlaid as
    dashed green reference outlines so deviations are visible.
    """
    L, W, H = spec.length_mm, spec.width_mm, spec.height_mm
    shapes = _family_shapes(spec)
    props = analytical_properties(spec)

    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    hole_sets = [spec.holes] + ([target.holes] if target is not None else [])
    for holes in hole_sets:
        for h in holes:
            r = h.diameter_mm / 2.0
            xs += [h.x_mm - r, h.x_mm + r]
            ys += [h.y_mm - r, h.y_mm + r]
    if spec.family == "stepped_shaft":
        zs += [H / 2.0 - W / 2.0, H / 2.0 + W / 2.0]
    if target is not None:
        xs += [target.length_mm]
        ys += [target.width_mm]
        zs += [target.height_mm]
    px = _padded(0.0, L, xs)
    py = _padded(0.0, W, ys)
    pz = _padded(0.0, H, zs)
    scale = min(_VIEW_W / (px[1] - px[0]), _VIEW_H / (pz[1] - pz[0]), _VIEW_H / (py[1] - py[0]))
    front = _View(40.0, 60.0, px, pz, scale)
    top = _View(500.0, 60.0, px, py, scale)

    out: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {_SVG_W} {_SVG_H}" '
        f'role="img" aria-label="Front and top views of {escape(spec.part_id)}">',
        _SVG_STYLE,
        f'<rect x="0" y="0" width="{_SVG_W}" height="{_SVG_H}" fill="#ffffff"/>',
        f'<text class="ttl" x="40" y="28">Front view (X-Z) - {escape(spec.family)}</text>',
        f'<text class="ttl" x="500" y="28">Top view (X-Y) - {escape(spec.part_id)}</text>',
    ]

    violating: set[int] = set()
    for msg in props["edge_violations"]:
        m = re.match(r"hole\[(\d+)\]", msg)
        if m:
            violating.add(int(m.group(1)))

    for view, prims, vname in ((front, shapes["front"], "front"), (top, shapes["top"], "top")):
        if spec.family == "stepped_shaft":
            # The STEP bounding box is the L x W x H envelope for every family.
            view_h = H if vname == "front" else W
            out.append(view.rect(0, 0, L, view_h, "env"))
        for p in prims:
            if p[0] == "rect":
                out.append(view.rect(p[1], p[2], p[3], p[4], p[5]))
            elif p[0] == "poly":
                out.append(view.poly(p[1], p[2]))
            elif p[0] == "line":
                out.append(view.line(p[1], p[2], p[3], p[4], p[5]))

    if target is not None:
        out.append(front.rect(0, 0, target.length_mm, target.height_mm, "tgt"))
        out.append(top.rect(0, 0, target.length_mm, target.width_mm, "tgt"))
        for h in target.holes:
            out.append(top.circle(h.x_mm, h.y_mm, h.diameter_mm / 2.0, "tgt"))

    hz0, hz1 = _hole_span_z(spec)
    for idx, h in enumerate(spec.holes):
        r = h.diameter_mm / 2.0
        bad = " bad" if idx in violating else ""
        out.append(top.circle(h.x_mm, h.y_mm, r, "hole" + bad))
        out.append(top.line(h.x_mm - r * 1.4, h.y_mm, h.x_mm + r * 1.4, h.y_mm, "center"))
        out.append(top.line(h.x_mm, h.y_mm - r * 1.4, h.x_mm, h.y_mm + r * 1.4, "center"))
        out.append(top.text(h.x_mm, h.y_mm, f"D{h.diameter_mm:g}", "small", dy=-r * top.s - 4))
        out.append(front.rect(h.x_mm - r, hz0, h.x_mm + r, hz1, "hhole" + bad))

    def dim_h(view: _View, u0: float, u1: float, v: float, label: str) -> None:
        yy = view.y(v)
        out.append(
            f'<line class="dim" x1="{view.x(u0):.2f}" y1="{yy:.2f}" x2="{view.x(u1):.2f}" y2="{yy:.2f}"/>'
        )
        for u in (u0, u1):
            out.append(
                f'<line class="dim" x1="{view.x(u):.2f}" y1="{yy - 4:.2f}" x2="{view.x(u):.2f}" y2="{yy + 4:.2f}"/>'
            )
        out.append(
            f'<text class="lbl" x="{(view.x(u0) + view.x(u1)) / 2:.2f}" y="{yy + 15:.2f}" '
            f'text-anchor="middle">{escape(label)}</text>'
        )

    def dim_v(view: _View, v0: float, v1: float, u: float, label: str) -> None:
        xx = view.x(u)
        out.append(
            f'<line class="dim" x1="{xx:.2f}" y1="{view.y(v0):.2f}" x2="{xx:.2f}" y2="{view.y(v1):.2f}"/>'
        )
        for v in (v0, v1):
            out.append(
                f'<line class="dim" x1="{xx - 4:.2f}" y1="{view.y(v):.2f}" x2="{xx + 4:.2f}" y2="{view.y(v):.2f}"/>'
            )
        cy = (view.y(v0) + view.y(v1)) / 2.0
        out.append(
            f'<text class="lbl" transform="translate({xx - 7:.2f},{cy:.2f}) rotate(-90)" '
            f'text-anchor="middle">{escape(label)}</text>'
        )

    x_dim = px[0] + 0.10 * (px[1] - px[0])
    dim_h(front, 0, L, pz[0] + 0.11 * (pz[1] - pz[0]), f"L = {L:g} mm")
    dim_v(front, 0, H, x_dim, f"H = {H:g} mm")
    dim_h(top, 0, L, py[0] + 0.11 * (py[1] - py[0]), f"L = {L:g} mm")
    dim_v(top, 0, W, x_dim, f"W = {W:g} mm")

    footer = (
        f"wall t = {spec.wall_thickness_mm:g} mm | holes: {len(spec.holes)} | "
        f"analytic volume = {props['volume_mm3']:g} mm^3"
    )
    if violating:
        footer += f" | edge-clearance violations: {len(violating)} (red)"
    out.append(f'<text class="small" x="40" y="{_SVG_H - 12}">{escape(footer)}</text>')
    if target is not None:
        out.append(
            f'<text class="small" x="520" y="{_SVG_H - 12}">dashed green = target envelope and holes</text>'
        )
    out.append("</svg>")
    return "".join(out)


# ---------------------------------------------------------------------------
# API endpoints (pure functions: payload dict -> JSON-serialisable dict)
# ---------------------------------------------------------------------------


def api_families() -> dict[str, Any]:
    return {
        "families": [{"name": f, "description": FAMILY_DESCRIPTIONS[f]} for f in PART_FAMILIES],
        "checks": list(CHECK_ORDER),
        "check_weights": dict(CHECK_WEIGHTS),
        "max_body_bytes": MAX_BODY_BYTES,
    }


def api_tasks() -> dict[str, Any]:
    return {"tasks": list_tasks()}


def _task_summary(task: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "part_id": task["target"].part_id,
        "task_id": task["task_id"],
        "tier": task["tier"],
        "family": task["family"],
        "injected_fault": task["injected_fault"],
    }


def api_render(data: Mapping[str, Any]) -> dict[str, Any]:
    spec = spec_from_dict(data.get("spec"), "spec")
    target = spec_from_dict(data["target"], "target") if data.get("target") is not None else None
    return {
        "spec": spec_to_dict(spec),
        "properties": analytical_properties(spec),
        "svg": render_svg(spec, target),
    }


def api_generate(data: Mapping[str, Any]) -> dict[str, Any]:
    spec = spec_from_dict(data.get("spec"), "spec")
    return {
        "spec": spec_to_dict(spec),
        "properties": analytical_properties(spec),
        "svg": render_svg(spec),
        "step_ap214": export_step_ap214(spec),
        "build123d_script": generate_build123d_script(spec),
    }


def _resolve_target(data: Mapping[str, Any]) -> tuple[PartSpec, dict[str, Any] | None, dict[str, Any] | None]:
    """Return (target, task summary or None, benchmark task or None)."""
    if data.get("task_id") is not None:
        task = get_task(data["task_id"])
        target = task["target"]
        if data.get("target") is not None:
            target = spec_from_dict(data["target"], "target")
        return target, _task_summary(task), task
    if data.get("target") is not None:
        return spec_from_dict(data["target"], "target"), None, None
    raise StudioError("provide a target spec or a task_id (PART-001..PART-024)")


def api_verify(data: Mapping[str, Any]) -> dict[str, Any]:
    """Verify uploaded STEP text, or a candidate spec, against a target spec or task."""
    tol = _tolerances(data)
    target, task_info, task = _resolve_target(data)
    candidate: PartSpec | None = None
    if data.get("step_text") is not None:
        step_text = _step_text_from(data)
    else:
        if data.get("candidate") is not None:
            candidate = spec_from_dict(data["candidate"], "candidate")
        elif task is not None:
            candidate = task["initial_draft"]
        else:
            raise StudioError("provide step_text or a candidate spec")
        step_text = export_step_ap214(candidate)

    res = _safe_verify(step_text, target, tol)
    out = _result_dict(res)
    out["target"] = spec_to_dict(target)
    out["task"] = task_info
    out["warnings"] = _step_warnings(step_text, res.parsed)
    out["tolerances"] = dict(tol)
    out["candidate"] = spec_to_dict(candidate) if candidate is not None else None
    if candidate is not None:
        out["svg"] = render_svg(candidate, target)
        out["properties"] = analytical_properties(candidate)
    else:
        out["svg"] = render_svg(target)
        out["properties"] = None
    out["report"] = build_report(step_text, target, res, candidate)
    return out


def api_repair(data: Mapping[str, Any]) -> dict[str, Any]:
    """Return the full verifier-guided repair trace for a task or custom specs."""
    target, task_info, task = _resolve_target(data)
    if data.get("candidate") is not None:
        candidate = spec_from_dict(data["candidate"], "candidate")
    elif task is not None:
        candidate = task["initial_draft"]
    else:
        raise StudioError("provide a candidate spec, or a task_id whose initial draft is used")
    steps = repair_trace(candidate, target, _max_repairs(data))
    final_spec = spec_from_dict(steps[-1]["candidate"])
    return {
        "task": task_info,
        "target": spec_to_dict(target),
        "initial_candidate": spec_to_dict(candidate),
        "steps": steps,
        "rewards": [s["reward"] for s in steps],
        "final_passed": steps[-1]["passed"],
        "final_step_ap214": export_step_ap214(final_spec),
        "final_build123d_script": generate_build123d_script(final_spec),
    }


def api_report(data: Mapping[str, Any]) -> dict[str, Any]:
    """JSON review report for a candidate spec or uploaded STEP text against a target."""
    return api_verify(data)["report"]


# ---------------------------------------------------------------------------
# Routing
# ---------------------------------------------------------------------------

_GET_ROUTES = {
    "/api/families": api_families,
    "/api/tasks": api_tasks,
}
_POST_ROUTES = {
    "/api/render": api_render,
    "/api/generate": api_generate,
    "/api/verify": api_verify,
    "/api/repair": api_repair,
    "/api/report": api_report,
}

_SECURITY_HEADERS = (
    ("X-Content-Type-Options", "nosniff"),
    ("Referrer-Policy", "no-referrer"),
    (
        "Content-Security-Policy",
        "default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; "
        "img-src 'self' data: blob:; connect-src 'self'; base-uri 'none'; form-action 'none'",
    ),
)


def _json_response(
    payload: Any, status: int = 200, headers: tuple[tuple[str, str], ...] = ()
) -> Response:
    body = json.dumps(payload, sort_keys=True, allow_nan=False).encode("utf-8")
    return Response(status, body, "application/json; charset=utf-8", _SECURITY_HEADERS + headers)


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._") or "part"
    return cleaned[:64]


def _download(data: Mapping[str, Any], kind: str) -> Response:
    spec = spec_from_dict(data.get("spec"), "spec")
    stem = _safe_filename(spec.part_id)
    if kind == "step":
        body, ctype, fname = export_step_ap214(spec).encode("utf-8"), "application/step", f"{stem}.step"
    elif kind == "script":
        body = generate_build123d_script(spec, f"{stem}.step").encode("utf-8")
        ctype, fname = "text/x-python; charset=utf-8", f"{stem}_build123d.py"
    elif kind == "report":
        target = spec_from_dict(data["target"], "target") if data.get("target") is not None else spec
        step_text = export_step_ap214(spec)
        res = verify_step_against_spec(step_text, target)
        report = build_report(step_text, target, res, spec)
        body = (json.dumps(report, indent=2, sort_keys=True) + "\n").encode("utf-8")
        ctype, fname = "application/json; charset=utf-8", f"{stem}_review_report.json"
    else:
        raise StudioError(f"unknown download kind {kind!r}; expected step, script or report", 404)
    disposition = ("Content-Disposition", f'attachment; filename="{fname}"')
    return Response(200, body, ctype, _SECURITY_HEADERS + (disposition,))


def index_html() -> bytes:
    return resources.files("agentic_cad").joinpath("studio.html").read_bytes()


def _query_json(query: Mapping[str, list[str]], key: str) -> Any:
    try:
        return json.loads(query[key][0])
    except json.JSONDecodeError:
        raise StudioError(f"{key} query parameter is not valid JSON") from None


def dispatch(method: str, path: str, body: bytes = b"") -> Response:
    """Route one request without touching a socket. Always returns a Response."""
    try:
        url = urlsplit(path)
        route = url.path.rstrip("/") or "/"
        method = method.upper()
        limit_mb = MAX_BODY_BYTES // (1024 * 1024)
        if len(body) > MAX_BODY_BYTES:
            raise StudioError(f"request body exceeds the {limit_mb} MB limit", 413)

        if method in ("GET", "HEAD"):
            if route == "/":
                return Response(200, index_html(), "text/html; charset=utf-8", _SECURITY_HEADERS)
            if route == "/api/health":
                return _json_response({"status": "ok", "app": "cad-repair-studio"})
            if route in _GET_ROUTES:
                return _json_response(_GET_ROUTES[route]())
            if route == "/api/download":
                query = parse_qs(url.query)
                if "spec" not in query:
                    raise StudioError("download requires a spec query parameter (URL-encoded JSON)")
                payload: dict[str, Any] = {"spec": _query_json(query, "spec")}
                if "target" in query:
                    payload["target"] = _query_json(query, "target")
                return _download(payload, (query.get("kind") or ["step"])[0])
            if route.startswith("/api/"):
                raise StudioError(f"unknown endpoint: {method} {route}", 404)
            raise StudioError("not found", 404)

        if method == "POST":
            if route in _POST_ROUTES:
                return _json_response(_POST_ROUTES[route](_parse_json_body(body)))
            if route == "/api/download":
                data = _parse_json_body(body)
                kind = data.get("kind", "step")
                if not isinstance(kind, str):
                    raise StudioError("kind must be a string")
                return _download(data, kind)
            if route in _GET_ROUTES or route in ("/", "/api/health"):
                raise StudioError(f"method POST not allowed on {route}", 405)
            raise StudioError(f"unknown endpoint: POST {route}", 404)

        raise StudioError(f"method {method} not allowed", 405)
    except StudioError as exc:
        return _json_response({"error": exc.message}, exc.status)
    except Exception:  # defensive: never leak tracebacks or crash on hostile input
        return _json_response({"error": "internal error while handling the request"}, 500)


class StudioRequestHandler(BaseHTTPRequestHandler):
    """Thin adapter from http.server to dispatch."""

    server_version = "CADRepairStudio/0.1"
    sys_version = ""

    def _send(self, resp: Response, include_body: bool = True) -> None:
        self.send_response(resp.status)
        self.send_header("Content-Type", resp.content_type)
        self.send_header("Content-Length", str(len(resp.body)))
        self.send_header("Cache-Control", "no-store")
        for key, value in resp.headers:
            self.send_header(key, value)
        self.end_headers()
        if include_body:
            self.wfile.write(resp.body)

    def _read_body(self) -> bytes | None:
        limit_mb = MAX_BODY_BYTES // (1024 * 1024)
        raw_len = self.headers.get("Content-Length")
        if raw_len is None:
            if self.headers.get("Transfer-Encoding", "").lower() == "chunked":
                self._send(_json_response({"error": "chunked request bodies are not supported"}, 411))
                return None
            return b""
        try:
            length = int(raw_len)
        except ValueError:
            length = -1
        if length < 0:
            self._send(_json_response({"error": "invalid Content-Length header"}, 400))
            return None
        if length > MAX_BODY_BYTES:
            self._send(_json_response({"error": f"request body exceeds the {limit_mb} MB limit"}, 413))
            self.close_connection = True
            return None
        return self.rfile.read(length)

    def do_GET(self) -> None:  # noqa: N802 - http.server naming
        self._send(dispatch("GET", self.path))

    def do_HEAD(self) -> None:  # noqa: N802
        self._send(dispatch("HEAD", self.path), include_body=False)

    def do_POST(self) -> None:  # noqa: N802
        body = self._read_body()
        if body is not None:
            self._send(dispatch("POST", self.path, body))

    def _method_not_allowed(self) -> None:
        self._send(dispatch(self.command, self.path))

    do_PUT = do_DELETE = do_PATCH = _method_not_allowed  # noqa: N815


def make_server(host: str = DEFAULT_HOST, port: int = DEFAULT_PORT) -> ThreadingHTTPServer:
    return ThreadingHTTPServer((host, port), StudioRequestHandler)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the local CAD Repair Studio web app.")
    parser.add_argument("--host", default=DEFAULT_HOST, help="Bind address (default: 127.0.0.1, loopback only).")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help="TCP port (default: 8765).")
    args = parser.parse_args(argv)
    server = make_server(args.host, args.port)
    bound_host, bound_port = server.server_address[:2]
    print(f"CAD Repair Studio running at http://{bound_host}:{bound_port}/ (Ctrl+C to stop)", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
