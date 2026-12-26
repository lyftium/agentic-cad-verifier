"""Export a self-contained 3D viewer of STEP solids before and after repair."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agentic_cad.cad_kernel import PART_FAMILIES
from agentic_cad.eval_suite import build_benchmark_tasks, repair_step_once
from agentic_cad.step_ap214 import _Parser, _read_faces, export_step_ap214
from agentic_cad.triangulate import triangulate
from agentic_cad.verifier import verify_step_against_spec


def _state(spec, target):
    step = export_step_ap214(spec)
    verdict = verify_step_against_spec(step, target)
    faces, _ = _read_faces(_Parser(step).entities())
    vertices = []
    index = {}
    triangles = []
    for face in faces:
        for tri in triangulate(face):
            ids = []
            for p in tri:
                p = tuple(p)
                if p not in index:
                    index[p] = len(vertices)
                    vertices.append(list(p))
                ids.append(index[p])
            triangles.append(ids)
    parsed = verdict.parsed
    return {
        "vertices": vertices,
        "triangles": triangles,
        "step": step,
        "passed": verdict.passed,
        "checks": verdict.checks,
        "diagnostics": verdict.diagnostics,
        "volume_mm3": parsed["volume_mm3"],
        "wall_thickness_mm": parsed["wall_thickness_mm"],
        "extents_mm": parsed["extents_mm"],
        "face_count": parsed["face_count"],
        "hole_count": len(parsed["hole_centers"]),
    }


def build_data():
    tasks = build_benchmark_tasks()
    items = []
    for family in PART_FAMILIES:
        candidates = [t for t in tasks if t["family"] == family and t["tier"] != "nominal"]
        task = next((t for t in candidates if t["tier"] == "multi_constraint"), candidates[0])
        target = task["target"]
        cand = task["initial_draft"]
        states = [_state(cand, target)]
        for _ in range(3):
            verdict = verify_step_against_spec(states[-1]["step"], target)
            if verdict.passed:
                break
            cand = repair_step_once(cand, target, verdict)
            states.append(_state(cand, target))
        items.append(
            {
                "id": target.part_id,
                "family": family,
                "fault": task["injected_fault"],
                "states": states,
            }
        )
    return items


def export_static_demo(destination: str | Path) -> Path:
    data = json.dumps(build_data(), separators=(",", ":"), allow_nan=False)
    data = data.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
    template = Path(__file__).with_name("static_demo.html").read_text(encoding="utf-8")
    if template.count("__CAD_DATA__") != 1:
        raise ValueError("demo template must contain one data placeholder")
    out = Path(destination)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(template.replace("__CAD_DATA__", data), encoding="utf-8")
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("cad-3d-demo.html"))
    args = parser.parse_args(argv)
    print(export_static_demo(args.out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
