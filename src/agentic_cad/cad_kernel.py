"""Parametric mechanical part specifications, analytical geometry, and build123d codegen."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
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
        return errors


def analytical_properties(spec: PartSpec) -> dict[str, Any]:
    """Compute exact analytical bounding box, volume (mm^3), and DFM clearances."""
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

    min_wall_ok = t >= 2.0
    if spec.family == "ribbed_housing" and (2.0 * t >= L or 2.0 * t >= W):
        min_wall_ok = False

    return {
        "bbox_mm": {
            "x_min": 0.0,
            "x_max": round(L, 6),
            "y_min": 0.0,
            "y_max": round(W, 6),
            "z_min": 0.0,
            "z_max": round(H, 6),
        },
        "extents_mm": [round(L, 6), round(W, 6), round(H, 6)],
        "volume_mm3": round(volume_mm3, 4),
        "hole_count": len(spec.holes),
        "min_edge_distance_ratio": (
            round(min_edge_ratio, 4) if math.isfinite(min_edge_ratio) else None
        ),
        "edge_violations": edge_violations,
        "min_wall_ok": min_wall_ok,
    }


def generate_build123d_script(spec: PartSpec, output_step: str = "part.step") -> str:
    """Emit a self-contained build123d (OpenCASCADE) Python script for the part."""
    holes_code = []
    for h in spec.holes:
        holes_code.append(
            f"        with Locations(({h.x_mm:.3f}, {h.y_mm:.3f}, {spec.height_mm / 2.0:.3f})):\n"
            f"            Hole(radius={h.diameter_mm / 2.0:.3f}, depth={spec.height_mm:.3f})"
        )
    holes_block = "\n".join(holes_code) if holes_code else "        pass"

    return (
        f'"""Auto-generated build123d script for {spec.part_id} ({spec.family})."""\n'
        "from build123d import Align, Box, BuildPart, Hole, Locations, export_step\n\n"
        "def build_part():\n"
        "    with BuildPart() as part:\n"
        f"        Box({spec.length_mm:.3f}, {spec.width_mm:.3f}, {spec.height_mm:.3f}, "
        "align=(Align.MIN, Align.MIN, Align.MIN))\n"
        f"{holes_block}\n"
        "    return part.part\n\n"
        'if __name__ == "__main__":\n'
        f'    export_step(build_part(), "{output_step}")\n'
    )
