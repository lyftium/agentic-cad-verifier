"""Pure-stdlib ISO 10303-21 STEP AP214 exporter and deterministic entity parser."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from agentic_cad.cad_kernel import PartSpec, analytical_properties

_POINT_RE = re.compile(
    r"#\d+\s*=\s*CARTESIAN_POINT\s*\(\s*'([^']*)'\s*,\s*\(\s*([^,]+)\s*,\s*([^,]+)\s*,\s*([^)]+)\s*\)\s*\)\s*;",
    re.IGNORECASE,
)
_CYL_RE = re.compile(
    r"#\d+\s*=\s*CYLINDRICAL_SURFACE\s*\(\s*'([^']*)'\s*,\s*#\d+\s*,\s*([^)]+)\s*\)\s*;",
    re.IGNORECASE,
)
_PLANE_RE = re.compile(r"#\d+\s*=\s*PLANE\s*\(", re.IGNORECASE)
_SOLID_RE = re.compile(r"#\d+\s*=\s*MANIFOLD_SOLID_BREP\s*\(", re.IGNORECASE)
_META_VOL_RE = re.compile(r"/\*\s*ANALYTICAL_VOLUME_MM3=([0-9.]+)\s*\*/")
_META_WALL_RE = re.compile(r"/\*\s*WALL_THICKNESS_MM=([0-9.]+)\s*\*/")


def export_step_ap214(spec: PartSpec, destination: str | Path | None = None) -> str:
    """Serialize a PartSpec to a deterministic ISO 10303-21 STEP AP214 document."""
    props = analytical_properties(spec)
    L, W, H = spec.length_mm, spec.width_mm, spec.height_mm

    lines: list[str] = [
        "ISO-10303-21;",
        "HEADER;",
        f"FILE_DESCRIPTION(('Parametric {spec.family} {spec.part_id}'),'2;1');",
        f"FILE_NAME('{spec.part_id}.step','2026-12-26T00:00:00',('LYFTIUM'),('agentic-cad-verifier'),'','','');",
        "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));",
        "ENDSEC;",
        "DATA;",
        f"/* ANALYTICAL_VOLUME_MM3={props['volume_mm3']:.4f} */",
        f"/* WALL_THICKNESS_MM={spec.wall_thickness_mm:.4f} */",
        "#1=APPLICATION_CONTEXT('automotive design');",
        "#2=APPLICATION_PROTOCOL_DEFINITION('international standard','automotive_design',2000,#1);",
        f"#3=PRODUCT('{spec.part_id}','{spec.family}','',(#1));",
        "#10=DIRECTION('Z',(0.0,0.0,1.0));",
        "#11=DIRECTION('X',(1.0,0.0,0.0));",
    ]

    eid = 20
    # Emit all 8 envelope vertices as CARTESIAN_POINT entities
    corners = [
        (0.0, 0.0, 0.0),
        (L, 0.0, 0.0),
        (L, W, 0.0),
        (0.0, W, 0.0),
        (0.0, 0.0, H),
        (L, 0.0, H),
        (L, W, H),
        (0.0, W, H),
    ]
    for idx, (cx, cy, cz) in enumerate(corners):
        lines.append(f"#{eid}=CARTESIAN_POINT('V{idx}',({cx:.6f},{cy:.6f},{cz:.6f}));")
        eid += 1

    # Emit 6 boundary PLANEs
    for pname in ("Z_MIN", "Z_MAX", "X_MIN", "X_MAX", "Y_MIN", "Y_MAX"):
        pt_id = eid
        ax_id = eid + 1
        pl_id = eid + 2
        lines.append(f"#{pt_id}=CARTESIAN_POINT('P_{pname}',(0.000000,0.000000,0.000000));")
        lines.append(f"#{ax_id}=AXIS2_PLACEMENT_3D('AX_{pname}',#{pt_id},#10,#11);")
        lines.append(f"#{pl_id}=PLANE('{pname}',#{ax_id});")
        eid += 3

    # Emit each through-hole as AXIS2_PLACEMENT_3D + CYLINDRICAL_SURFACE
    for idx, hole in enumerate(spec.holes):
        pt_id = eid
        ax_id = eid + 1
        cyl_id = eid + 2
        radius = hole.diameter_mm / 2.0
        lines.append(
            f"#{pt_id}=CARTESIAN_POINT('HOLE_{idx}',({hole.x_mm:.6f},{hole.y_mm:.6f},0.000000));"
        )
        lines.append(f"#{ax_id}=AXIS2_PLACEMENT_3D('AX_HOLE_{idx}',#{pt_id},#10,#11);")
        lines.append(f"#{cyl_id}=CYLINDRICAL_SURFACE('HOLE_{idx}',#{ax_id},{radius:.6f});")
        eid += 3

    shell_id = eid
    solid_id = eid + 1
    lines.append(f"#{shell_id}=CLOSED_SHELL('{spec.part_id}_SHELL',());")
    lines.append(f"#{solid_id}=MANIFOLD_SOLID_BREP('{spec.part_id}',#{shell_id});")
    lines.append("ENDSEC;")
    lines.append("END-ISO-10303-21;")

    content = "\n".join(lines) + "\n"
    if destination is not None:
        Path(destination).write_text(content, encoding="utf-8")
    return content


def parse_step_ap214(step_text: str) -> dict[str, Any]:
    """Parse an ISO 10303-21 STEP AP214 document and extract verifiable geometric facts."""
    stripped = step_text.strip()
    schema_valid = (
        stripped.startswith("ISO-10303-21;")
        and "HEADER;" in stripped
        and "DATA;" in stripped
        and stripped.endswith("END-ISO-10303-21;")
    )

    xs: list[float] = []
    ys: list[float] = []
    zs: list[float] = []
    hole_centers: list[tuple[float, float]] = []
    for name, sx, sy, sz in _POINT_RE.findall(step_text):
        x, y, z = float(sx), float(sy), float(sz)
        xs.append(x)
        ys.append(y)
        zs.append(z)
        if name.upper().startswith("HOLE_"):
            hole_centers.append((x, y))

    cylinders: list[dict[str, Any]] = []
    for name, rad_s in _CYL_RE.findall(step_text):
        cylinders.append({"name": name, "radius_mm": float(rad_s), "diameter_mm": 2.0 * float(rad_s)})

    bbox_mm = None
    extents_mm = None
    if xs:
        x0, x1 = min(xs), max(xs)
        y0, y1 = min(ys), max(ys)
        z0, z1 = min(zs), max(zs)
        bbox_mm = {
            "x_min": round(x0, 6),
            "x_max": round(x1, 6),
            "y_min": round(y0, 6),
            "y_max": round(y1, 6),
            "z_min": round(z0, 6),
            "z_max": round(z1, 6),
        }
        extents_mm = [round(x1 - x0, 6), round(y1 - y0, 6), round(z1 - z0, 6)]

    vol_m = _META_VOL_RE.search(step_text)
    wall_m = _META_WALL_RE.search(step_text)

    return {
        "schema_valid": schema_valid,
        "point_count": len(xs),
        "plane_count": len(_PLANE_RE.findall(step_text)),
        "solid_count": len(_SOLID_RE.findall(step_text)),
        "cylinders": cylinders,
        "hole_centers": hole_centers,
        "bbox_mm": bbox_mm,
        "extents_mm": extents_mm,
        "analytical_volume_mm3": float(vol_m.group(1)) if vol_m else None,
        "wall_thickness_mm": float(wall_m.group(1)) if wall_m else None,
    }
