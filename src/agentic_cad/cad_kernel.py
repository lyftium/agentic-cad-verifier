"""Parametric mechanical part specifications, analytical geometry, and build123d codegen."""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Mapping

PART_FAMILIES = (
    "flanged_plate",
    "l_bracket",
    "stepped_shaft",
    "clevis_lug",
    "ribbed_housing",
)


@dataclass(frozen=True)
class HoleFeature:
    """Through-hole along the Z axis (mm)."""

    x_mm: float
    y_mm: float
    diameter_mm: float


@dataclass(frozen=True)
class PartSpec:
    """Canonical parametric CAD specification in millimetres."""

    part_id: str
    family: str
    length_mm: float
    width_mm: float
    height_mm: float
    wall_thickness_mm: float = 4.0
    fillet_radius_mm: float = 0.0
    holes: tuple[HoleFeature, ...] = field(default_factory=tuple)
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def validate(self) -> list[str]:
        errors: list[str] = []
        if self.family not in PART_FAMILIES:
            errors.append(f"unknown family: {self.family}")
        for name, val in (
            ("length_mm", self.length_mm),
            ("width_mm", self.width_mm),
            ("height_mm", self.height_mm),
            ("wall_thickness_mm", self.wall_thickness_mm),
        ):
            if not math.isfinite(val) or val <= 0.0:
                errors.append(f"{name} must be finite and > 0")
        if not math.isfinite(self.fillet_radius_mm) or self.fillet_radius_mm < 0.0:
            errors.append("fillet_radius_mm must be finite and >= 0")
        for idx, hole in enumerate(self.holes):
            if not math.isfinite(hole.diameter_mm) or hole.diameter_mm <= 0.0:
                errors.append(f"hole[{idx}].diameter_mm must be > 0")
            for axis in ("x_mm", "y_mm"):
                if not math.isfinite(getattr(hole, axis)):
                    errors.append(f"hole[{idx}].{axis} must be finite")
        return errors


def analytical_properties(spec: PartSpec) -> dict[str, Any]:
    """Compute bounding box, volume (mm^3), and DFM clearances of the generated solid."""
    try:
        hash(spec)
    except TypeError:
        return _properties(spec)
    return copy.deepcopy(_cached_properties(spec))


def _properties(spec: PartSpec) -> dict[str, Any]:
    """Compute bounding box, volume (mm^3), and DFM clearances of the generated solid."""
    L, W, H, t = spec.length_mm, spec.width_mm, spec.height_mm, spec.wall_thickness_mm

    if spec.family == "flanged_plate":
        base_vol = L * W * H
        hole_depth = H
    elif spec.family == "l_bracket":
        # Two orthogonal legs of thickness t inside L x W x H envelope
        leg_h = min(t, H)
        leg_l = min(t, L)
        base_vol = (L * W * leg_h) + (leg_l * W * max(0.0, H - leg_h))
        hole_depth = leg_h
    elif spec.family == "stepped_shaft":
        # Two coaxial cylindrical steps along X: diameter W on 60% L, diameter 0.7*W on 40% L
        r1 = W / 2.0
        r2 = (0.7 * W) / 2.0
        base_vol = math.pi * (r1 * r1) * (0.6 * L) + math.pi * (r2 * r2) * (0.4 * L)
        hole_depth = H
    elif spec.family == "clevis_lug":
        # Base block (40% L) + two ears of thickness t separated by central slot
        ear_t = min(t, W / 3.0)
        base_vol = (0.4 * L) * W * H + (0.6 * L) * (2.0 * ear_t) * H
        hole_depth = 2.0 * ear_t
    elif spec.family == "ribbed_housing":
        # Outer box L x W x H minus inner pocket leaving wall_thickness t on 4 sides + floor
        inner_l = max(0.0, L - 2.0 * t)
        inner_w = max(0.0, W - 2.0 * t)
        inner_h = max(0.0, H - t)
        base_vol = (L * W * H) - (inner_l * inner_w * inner_h)
        hole_depth = t
    else:
        raise ValueError(f"Unsupported part family: {spec.family}")

    hole_vol = sum(
        math.pi * ((h.diameter_mm / 2.0) ** 2) * hole_depth for h in spec.holes
    )
    # Corner fillet relief approximation on vertical edges (4 corners)
    fillet_vol = (
        4.0 * ((1.0 - math.pi / 4.0) * (spec.fillet_radius_mm ** 2)) * H
        if spec.fillet_radius_mm > 0.0
        else 0.0
    )
    volume_mm3 = max(0.0, base_vol - hole_vol - fillet_vol)

    # Edge clearance check for each hole inside [0, L] x [0, W]
    min_edge_ratio = float("inf")
    edge_violations: list[str] = []
    for idx, hole in enumerate(spec.holes):
        d = hole.diameter_mm
        dist_edge = min(hole.x_mm, L - hole.x_mm, hole.y_mm, W - hole.y_mm)
        ratio = dist_edge / d if d > 0 else 0.0
        min_edge_ratio = min(min_edge_ratio, ratio)
        if ratio < 1.5:
            edge_violations.append(
                f"hole[{idx}] edge distance {dist_edge:.2f} mm < 1.5*D ({1.5 * d:.2f} mm)"
            )

    physical_wall = t
    if spec.family == "flanged_plate":
        physical_wall = min(L, W, H)
    elif spec.family == "stepped_shaft":
        physical_wall = 0.7 * W
    min_wall_ok = physical_wall >= 2.0
    if spec.family == "ribbed_housing" and (2.0 * t >= L or 2.0 * t >= W):
        min_wall_ok = False

    bbox = [0.0, L, 0.0, W, 0.0, H]
    if spec.family == "stepped_shaft":
        bbox = [0.0, L, 0.0, W, H / 2.0 - W / 2.0, H / 2.0 + W / 2.0]

    # Report the volume and bounds of the exported tessellated solid when it is valid.
    from agentic_cad.mesh import GeometryError, build_mesh, mesh_volume

    try:
        mesh = build_mesh(spec)
    except GeometryError:
        mesh = None
    if mesh is not None:
        volume_mm3 = mesh_volume([face.loops for face in mesh.faces])
        pts = [p for face in mesh.faces for loop in face.loops for p in loop]
        bbox = []
        for k in range(3):
            bbox.extend((min(p[k] for p in pts), max(p[k] for p in pts)))

    return {
        "bbox_mm": {
            "x_min": round(bbox[0], 6),
            "x_max": round(bbox[1], 6),
            "y_min": round(bbox[2], 6),
            "y_max": round(bbox[3], 6),
            "z_min": round(bbox[4], 6),
            "z_max": round(bbox[5], 6),
        },
        "extents_mm": [round(bbox[1] - bbox[0], 6), round(bbox[3] - bbox[2], 6), round(bbox[5] - bbox[4], 6)],
        "volume_mm3": round(volume_mm3, 4),
        "hole_count": len(spec.holes),
        "min_edge_distance_ratio": (
            round(min_edge_ratio, 4) if math.isfinite(min_edge_ratio) else None
        ),
        "edge_violations": edge_violations,
        "min_wall_ok": min_wall_ok,
    }


_cached_properties = lru_cache(maxsize=512)(_properties)


def generate_build123d_script(spec: PartSpec, output_step: str = "part.step") -> str:
    """Emit a self-contained build123d (OpenCASCADE) Python script for the part."""
    from agentic_cad.mesh import build_mesh, family_boxes

    build_mesh(spec)  # Reject the same unsupported geometry as the STEP exporter.
    L, W, H = spec.length_mm, spec.width_mm, spec.height_mm
    lines = [
        f'"""Auto-generated build123d script for {spec.family}."""',
        "from build123d import Align, Axis, Box, Cylinder, Pos, Rot, export_step, fillet",
        "",
        "",
        "def build_part():",
    ]
    if spec.family == "stepped_shaft":
        lines += [
            f"    first = Pos(0, {W / 2!r}, {H / 2!r}) * Rot(0, 90, 0) * "
            f"Cylinder({W / 2!r}, {0.6 * L!r}, align=(Align.CENTER, Align.CENTER, Align.MIN))",
            f"    second = Pos({0.6 * L!r}, {W / 2!r}, {H / 2!r}) * Rot(0, 90, 0) * "
            f"Cylinder({0.35 * W!r}, {0.4 * L!r}, align=(Align.CENTER, Align.CENTER, Align.MIN))",
            "    part = first + second",
        ]
    else:
        boxes = family_boxes(spec)
        lines.append(f"    boxes = {[tuple(float(v) for v in b) for b in boxes]!r}")
        lines += [
            "    part = None",
            "    for x0, x1, y0, y1, z0, z1 in boxes:",
            "        block = Pos(x0, y0, z0) * Box(",
            "            x1 - x0, y1 - y0, z1 - z0, align=(Align.MIN, Align.MIN, Align.MIN)",
            "        )",
            "        part = block if part is None else part + block",
        ]
        if spec.fillet_radius_mm > 0:
            lines.append(
                f"    part = fillet(part.edges().filter_by(Axis.Z), radius={spec.fillet_radius_mm!r})"
            )

    bottom = min(0.0, H / 2.0 - W / 2.0) - 1.0
    top = max(H, H / 2.0 + W / 2.0) + 1.0
    for h in spec.holes:
        lines.append(
            f"    part -= Pos({h.x_mm!r}, {h.y_mm!r}, {bottom!r}) * "
            f"Cylinder({h.diameter_mm / 2.0!r}, {top - bottom!r}, "
            "align=(Align.CENTER, Align.CENTER, Align.MIN))"
        )
    lines += [
        "    return part",
        "",
        "",
        'if __name__ == "__main__":',
        f"    export_step(build_part(), {output_step!r})",
        "",
    ]
    return "\n".join(lines)
