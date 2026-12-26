import json
import re

from agentic_cad.cad_kernel import PART_FAMILIES
from agentic_cad.mesh import mesh_volume
from agentic_cad.static_demo import export_static_demo
from agentic_cad.step_ap214 import parse_step_ap214


def test_static_demo_matches_embedded_step_solids(tmp_path):
    out = export_static_demo(tmp_path / "demo.html")
    html = out.read_text(encoding="utf-8")
    assert "__CAD_DATA__" not in html
    match = re.search(
        r'<script id="cad-data" type="application/json">(.*?)</script>', html, re.S
    )
    assert match is not None
    parts = json.loads(match.group(1))
    assert [p["family"] for p in parts] == list(PART_FAMILIES)
    for part in parts:
        assert not part["states"][0]["passed"]
        assert part["states"][-1]["passed"]
        for state in part["states"]:
            parsed = parse_step_ap214(state["step"])
            vertices = [tuple(v) for v in state["vertices"]]
            triangles = [
                [[vertices[i] for i in tri]] for tri in state["triangles"]
            ]
            volume = mesh_volume(triangles)
            assert abs(volume - parsed["volume_mm3"]) < 0.01
            assert state["volume_mm3"] == parsed["volume_mm3"]
            assert state["hole_count"] == len(parsed["hole_centers"])
    assert not re.search(r'<(?:script|link)[^>]+(?:src|href)=', html)
