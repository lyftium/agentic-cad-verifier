"""Pure-stdlib ISO 10303-21 STEP AP214 solid exporter and boundary-representation reader."""

from __future__ import annotations

import copy
import math
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

from agentic_cad.cad_kernel import PartSpec
from agentic_cad.mesh import (
    build_mesh,
    cross,
    dot,
    mesh_volume,
    newell,
    point_in_loops,
    sub,
)


def _num(v: float) -> str:
    return f"{(round(float(v), 6) + 0.0):.6f}"


def _str(v: str) -> str:
    text = "".join(c if 32 <= ord(c) < 127 else "_" for c in str(v))
    return "'" + text.replace("'", "''").replace("\\", "_") + "'"


def _refs(ids) -> str:
    return "(" + ",".join(f"#{i}" for i in ids) + ")"


class _Writer:
    def __init__(self) -> None:
        self.lines: list[str] = []
        self.cache: dict[str, int] = {}

    def add(self, kind: str, *args: Any, share: bool = False) -> int:
        body = f"{kind}({','.join(self._fmt(a) for a in args)})"
        return self.raw(body, share)

    def raw(self, body: str, share: bool = False) -> int:
        if share and body in self.cache:
            return self.cache[body]
        eid = len(self.lines) + 1
        self.lines.append(f"#{eid}={body};")
        if share:
            self.cache[body] = eid
        return eid

    @staticmethod
    def _fmt(a: Any) -> str:
        if isinstance(a, _R):
            return f"#{a.id}"
        if isinstance(a, _Raw):
            return a.text
        if isinstance(a, str):
            return _str(a)
        if isinstance(a, (tuple, list)):
            return "(" + ",".join(_Writer._fmt(x) for x in a) + ")"
        if isinstance(a, float):
            return _num(a)
        if isinstance(a, int):
            return str(a)
        raise TypeError(type(a))


class _R:
    def __init__(self, id: int):
        self.id = id


class _Raw:
    def __init__(self, text: str):
        self.text = text


R = _R
TRUE = _Raw(".T.")
FALSE = _Raw(".F.")
DERIVED = _Raw("*")
NONE = _Raw("$")


def _unit(v):
    length = math.sqrt(dot(v, v))
    if length <= 0:
        raise ValueError("degenerate direction")
    return tuple(c / length for c in v)


def export_step_ap214(spec: PartSpec, destination: str | Path | None = None) -> str:
    """Serialize a PartSpec as a closed STEP AP214 manifold solid in millimetres."""
    content = _export_cached(spec) if _hashable(spec) else _export(spec)
    if destination is not None:
        Path(destination).write_text(content, encoding="utf-8")
    return content


def _hashable(spec: PartSpec) -> bool:
    try:
        hash(spec)
        return True
    except TypeError:
        return False


def _export(spec: PartSpec) -> str:
    mesh = build_mesh(spec)
    w = _Writer()

    def point(p):
        return w.add("CARTESIAN_POINT", "", tuple(float(c) for c in p), share=True)

    def direction(d):
        # Preserve more precision for directions than for coordinates.
        vals = ",".join(f"{(float(c) + 0.0):.10f}" for c in d)
        return w.raw(f"DIRECTION('',({vals}))", share=True)

    vertices: dict[tuple, int] = {}
    edges: dict[tuple, tuple[int, tuple, tuple]] = {}

    def vertex(p):
        if p not in vertices:
            vertices[p] = w.add("VERTEX_POINT", "", R(point(p)))
        return vertices[p]

    def oriented_edge(a, b):
        key = (a, b) if a <= b else (b, a)
        if key not in edges:
            s, e = key
            d = _unit(sub(e, s))
            vec = w.add("VECTOR", "", R(direction(d)), 1.0)
            line = w.add("LINE", "", R(point(s)), R(vec))
            edge = w.add("EDGE_CURVE", "", R(vertex(s)), R(vertex(e)), R(line), TRUE)
            edges[key] = (edge, s, e)
        edge, s, _ = edges[key]
        return w.add("ORIENTED_EDGE", "", DERIVED, DERIVED, R(edge), TRUE if a == s else FALSE)

    face_ids = []
    for face in mesh.faces:
        n = _unit(newell(face.loops[0]))
        first = face.loops[0]
        ref = _unit(sub(first[1], first[0]))
        axis = w.add(
            "AXIS2_PLACEMENT_3D", "", R(point(first[0])), R(direction(n)), R(direction(ref))
        )
        plane = w.add("PLANE", "", R(axis))
        bounds = []
        for li, loop in enumerate(face.loops):
            oe = [R(oriented_edge(loop[k], loop[(k + 1) % len(loop)])) for k in range(len(loop))]
            edge_loop = w.add("EDGE_LOOP", "", oe)
            bounds.append(R(w.add("FACE_OUTER_BOUND" if li == 0 else "FACE_BOUND", "", R(edge_loop), TRUE)))
        face_ids.append(w.add("ADVANCED_FACE", face.name, bounds, R(plane), TRUE))

    shell = w.add("CLOSED_SHELL", f"{spec.part_id}_SHELL", [R(i) for i in face_ids])
    solid = w.add("MANIFOLD_SOLID_BREP", spec.part_id, R(shell))

    app = w.add("APPLICATION_CONTEXT", "core data for automotive mechanical design processes")
    w.add("APPLICATION_PROTOCOL_DEFINITION", "international standard", "automotive_design", 2000, R(app))
    pctx = w.add("PRODUCT_CONTEXT", "", R(app), "mechanical")
    product = w.add("PRODUCT", spec.part_id, spec.family, "", [R(pctx)])
    formation = w.add("PRODUCT_DEFINITION_FORMATION", "", "", R(product))
    dctx = w.add("PRODUCT_DEFINITION_CONTEXT", "part definition", R(app), "design")
    definition = w.add("PRODUCT_DEFINITION", "design", "", R(formation), R(dctx))
    shape = w.add("PRODUCT_DEFINITION_SHAPE", "", "", R(definition))

    length = w.raw("( LENGTH_UNIT() NAMED_UNIT(*) SI_UNIT(.MILLI.,.METRE.) )")
    angle = w.raw("( NAMED_UNIT(*) PLANE_ANGLE_UNIT() SI_UNIT($,.RADIAN.) )")
    solid_angle = w.raw("( NAMED_UNIT(*) SI_UNIT($,.STERADIAN.) SOLID_ANGLE_UNIT() )")
    uncertainty = w.add(
        "UNCERTAINTY_MEASURE_WITH_UNIT",
        _Raw("LENGTH_MEASURE(0.000001)"),
        R(length),
        "distance_accuracy_value",
        "confusion accuracy",
    )
    context = w.raw(
        "( GEOMETRIC_REPRESENTATION_CONTEXT(3) "
        f"GLOBAL_UNCERTAINTY_ASSIGNED_CONTEXT((#{uncertainty})) "
        f"GLOBAL_UNIT_ASSIGNED_CONTEXT((#{length},#{angle},#{solid_angle})) "
        "REPRESENTATION_CONTEXT('3D','3D context with units') )"
    )
    origin = w.add(
        "AXIS2_PLACEMENT_3D",
        "",
        R(point((0.0, 0.0, 0.0))),
        R(direction((0.0, 0.0, 1.0))),
        R(direction((1.0, 0.0, 0.0))),
    )
    rep = w.add("ADVANCED_BREP_SHAPE_REPRESENTATION", spec.part_id, [R(solid), R(origin)], R(context))
    w.add("SHAPE_DEFINITION_REPRESENTATION", R(shape), R(rep))

    header = [
        "ISO-10303-21;",
        "HEADER;",
        f"FILE_DESCRIPTION(({_str(f'Parametric {spec.family} {spec.part_id}')}),'2;1');",
        f"FILE_NAME({_str(spec.part_id + '.step')},'2026-12-26T00:00:00',('LYFTIUM'),('agentic-cad-verifier'),'','','');",
        "FILE_SCHEMA(('AUTOMOTIVE_DESIGN { 1 0 10303 214 1 1 1 1 }'));",
        "ENDSEC;",
        "DATA;",
    ]
    return "\n".join(header + w.lines + ["ENDSEC;", "END-ISO-10303-21;"]) + "\n"


_export_cached = lru_cache(maxsize=256)(_export)


class Ref(int):
    pass


class Enum(str):
    pass


_TOKEN_RE = re.compile(
    r"(?P<ws>\s+)"
    r"|(?P<comment>/\*.*?\*/)"
    r"|(?P<str>'(?:[^']|'')*')"
    r"|(?P<ref>\#\d+)"
    r"|(?P<enum>\.[A-Z_][A-Z_0-9]*\.)"
    r"|(?P<num>[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?)"
    r"|(?P<id>[A-Z_][A-Z_0-9-]*)"
    r"|(?P<punct>[(),;=$*])",
    re.S | re.I,
)


class _Parser:
    def __init__(self, text: str):
        self.tokens: list[Any] = []
        pos = 0
        for m in _TOKEN_RE.finditer(text):
            if m.start() != pos:
                raise ValueError(f"invalid STEP syntax at character {pos}")
            pos = m.end()
            kind = m.lastgroup
            val = m.group()
            if kind in ("ws", "comment"):
                continue
            if kind == "str":
                self.tokens.append(_String(val[1:-1].replace("''", "'")))
            elif kind == "ref":
                self.tokens.append(Ref(int(val[1:])))
            elif kind == "enum":
                self.tokens.append(Enum(val))
            elif kind == "num":
                self.tokens.append(float(val) if any(c in val for c in ".eE") else int(val))
            elif kind == "id":
                self.tokens.append(_Ident(val.upper()))
            else:
                self.tokens.append(_Punct(val))
        if pos != len(text):
            raise ValueError(f"invalid STEP syntax at character {pos}")
        self.i = 0

    def peek(self):
        if self.i >= len(self.tokens):
            raise ValueError("unexpected end of STEP file")
        return self.tokens[self.i]

    def pop(self):
        v = self.peek()
        self.i += 1
        return v

    def expect(self, p):
        v = self.pop()
        if not isinstance(v, _Punct) or v != p:
            raise ValueError(f"expected '{p}' in STEP file")

    def value(self, depth=0):
        if depth > 64:
            raise ValueError("STEP nesting is too deep")
        v = self.pop()
        if isinstance(v, _Punct):
            if v == "(":
                items = []
                if isinstance(self.peek(), _Punct) and self.peek() == ")":
                    self.pop()
                    return items
                while True:
                    items.append(self.value(depth + 1))
                    sep = self.pop()
                    if isinstance(sep, _Punct) and sep == ")":
                        return items
                    if not (isinstance(sep, _Punct) and sep == ","):
                        raise ValueError("invalid STEP list")
            if v in ("$", "*"):
                return None
            raise ValueError(f"unexpected '{v}' in STEP file")
        if isinstance(v, _Ident):
            self.expect("(")
            self.i -= 1
            return (str(v), self.value(depth + 1))
        if isinstance(v, (int, float)) and not isinstance(v, Ref):
            if not math.isfinite(v):
                raise ValueError("non-finite STEP number")
        return v

    def entities(self):
        # Locate the DATA section.
        while self.i < len(self.tokens):
            v = self.pop()
            if isinstance(v, _Ident) and v == "DATA":
                self.expect(";")
                break
        else:
            raise ValueError("missing DATA section")

        entities: dict[int, tuple[str, list]] = {}
        while True:
            v = self.pop()
            if isinstance(v, _Ident) and v == "ENDSEC":
                self.expect(";")
                break
            if not isinstance(v, Ref):
                raise ValueError("expected a STEP entity")
            self.expect("=")
            if int(v) in entities:
                raise ValueError(f"duplicate STEP entity #{int(v)}")
            nxt = self.peek()
            if isinstance(nxt, _Punct) and nxt == "(":
                self.pop()
                parts = []
                while not (isinstance(self.peek(), _Punct) and self.peek() == ")"):
                    parts.append(self.value())
                self.pop()
                entities[int(v)] = ("COMPLEX", parts)
            else:
                ent = self.value()
                if not isinstance(ent, tuple):
                    raise ValueError("invalid STEP entity")
                entities[int(v)] = ent
            self.expect(";")
        return entities


class _String(str):
    pass


class _Ident(str):
    pass


class _Punct(str):
    pass


def _empty(schema_valid: bool, error: str) -> dict[str, Any]:
    return {
        "schema_valid": schema_valid,
        "geometry_valid": False,
        "geometry_error": error,
        "point_count": 0,
        "plane_count": 0,
        "face_count": 0,
        "solid_count": 0,
        "cylinders": [],
        "hole_centers": [],
        "bbox_mm": None,
        "extents_mm": None,
        "analytical_volume_mm3": None,
        "volume_mm3": None,
        "wall_thickness_mm": None,
    }


def _read_faces(entities):
    def get(ref, *kinds):
        if not isinstance(ref, Ref) or int(ref) not in entities:
            raise ValueError(f"missing STEP reference {ref}")
        kind, args = entities[int(ref)]
        if kinds and kind not in kinds:
            raise ValueError(f"STEP entity #{int(ref)} is {kind}, expected {' or '.join(kinds)}")
        return kind, args

    def coords(ref):
        _, args = get(ref, "CARTESIAN_POINT")
        p = tuple(float(c) for c in args[1])
        if len(p) != 3:
            raise ValueError("expected a 3D Cartesian point")
        return p

    def vertex(ref):
        _, args = get(ref, "VERTEX_POINT")
        return coords(args[1])

    for kind, args in entities.values():
        if kind == "COMPLEX":
            names = {p[0]: p[1] for p in args if isinstance(p, tuple)}
            if "LENGTH_UNIT" in names:
                si = names.get("SI_UNIT")
                if si != [Enum(".MILLI."), Enum(".METRE.")]:
                    raise ValueError("only STEP length units in millimetres are supported")

    solids = [
        (eid, kind, args)
        for eid, (kind, args) in entities.items()
        if kind in ("MANIFOLD_SOLID_BREP", "FACETED_BREP")
    ]
    if len(solids) != 1:
        raise ValueError(f"expected one solid, found {len(solids)}")
    _, shell = get(solids[0][2][1], "CLOSED_SHELL")
    if not shell[1]:
        raise ValueError("CLOSED_SHELL contains no faces")

    faces = []
    planes = 0
    for fref in shell[1]:
        fkind, fa = get(fref, "ADVANCED_FACE", "FACE_SURFACE", "FACE")
        loops = []
        outer_flags = []
        for bref in fa[1]:
            bkind, ba = get(bref, "FACE_BOUND", "FACE_OUTER_BOUND")
            lkind, la = get(ba[1], "EDGE_LOOP", "POLY_LOOP")
            loop = []
            if lkind == "POLY_LOOP":
                loop = [coords(p) for p in la[1]]
            else:
                previous_end = None
                first_start = None
                for eref in la[1]:
                    _, oe = get(eref, "ORIENTED_EDGE")
                    _, edge = get(oe[3], "EDGE_CURVE")
                    get(edge[3], "LINE")
                    a, b = vertex(edge[1]), vertex(edge[2])
                    forward = (oe[4] == ".T.") == (edge[4] == ".T.")
                    if not forward:
                        a, b = b, a
                    if previous_end is not None and previous_end != a:
                        raise ValueError("disconnected edge loop")
                    if first_start is None:
                        first_start = a
                    loop.append(a)
                    previous_end = b
                if previous_end != first_start:
                    raise ValueError("edge loop is not closed")
            if len(loop) < 3:
                raise ValueError("face loop has fewer than three vertices")
            if ba[2] == ".F.":
                loop.reverse()
            loops.append(loop)
            outer_flags.append(bkind == "FACE_OUTER_BOUND")
        if not loops:
            raise ValueError("face has no boundary")
        if True in outer_flags:
            idx = outer_flags.index(True)
            loops.insert(0, loops.pop(idx))

        n = newell(loops[0])
        if math.sqrt(dot(n, n)) <= 1e-12:
            raise ValueError("degenerate face")
        n = _unit(n)
        origin = loops[0][0]
        for loop in loops:
            for p in loop:
                if abs(dot(sub(p, origin), n)) > 1e-3:
                    raise ValueError("non-planar face")

        if fkind != "FACE":
            _, plane = get(fa[2], "PLANE")
            planes += 1
            _, placement = get(plane[1], "AXIS2_PLACEMENT_3D")
            p0 = coords(placement[1])
            _, dr = get(placement[2], "DIRECTION")
            pn = _unit(tuple(float(c) for c in dr[1]))
            if fa[3] == ".F.":
                pn = tuple(-c for c in pn)
            if dot(pn, n) < 0.999:
                raise ValueError("face orientation does not match its plane")
            if abs(dot(sub(origin, p0), pn)) > 1e-3:
                raise ValueError("face boundary does not lie on its plane")
        faces.append(loops)

    edge_counts: Counter = Counter()
    for loops in faces:
        for loop in loops:
            for i, a in enumerate(loop):
                b = loop[(i + 1) % len(loop)]
                if a == b:
                    raise ValueError("zero-length edge")
                edge_counts[(a, b)] += 1
    for (a, b), count in edge_counts.items():
        if count != 1 or edge_counts.get((b, a), 0) != 1:
            raise ValueError("shell is not closed or faces are inconsistently oriented")

    return faces, planes


def _detect_holes(faces, normals):
    vertical = [i for i, n in enumerate(normals) if abs(n[2]) < 1e-5]
    edge_faces = defaultdict(list)
    for i in vertical:
        for loop in faces[i]:
            for k, a in enumerate(loop):
                b = loop[(k + 1) % len(loop)]
                if abs(a[0] - b[0]) < 1e-6 and abs(a[1] - b[1]) < 1e-6:
                    edge_faces[tuple(sorted((a, b)))].append(i)

    parent = {i: i for i in vertical}

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for ids in edge_faces.values():
        for j in ids[1:]:
            parent[find(j)] = find(ids[0])

    groups = defaultdict(list)
    for i in vertical:
        groups[find(i)].append(i)

    holes = []
    for ids in groups.values():
        pts = sorted({(p[0], p[1]) for i in ids for loop in faces[i] for p in loop})
        if len(pts) < 8:
            continue
        cx = (min(p[0] for p in pts) + max(p[0] for p in pts)) / 2.0
        cy = (min(p[1] for p in pts) + max(p[1] for p in pts)) / 2.0
        distances = [math.hypot(x - cx, y - cy) for x, y in pts]
        radius = sum(distances) / len(distances)
        if radius <= 0 or max(abs(d - radius) for d in distances) > max(0.002, radius * 0.002):
            continue
        inward = True
        for i in ids:
            # Average the face vertices to get a point near its center.
            xy = [(v[0], v[1]) for v in faces[i][0]]
            mx = sum(v[0] for v in xy) / len(xy)
            my = sum(v[1] for v in xy) / len(xy)
            if normals[i][0] * (mx - cx) + normals[i][1] * (my - cy) >= 0:
                inward = False
                break
        if inward:
            holes.append((round(cx, 6), round(cy, 6), radius, ids[0], ids))
    holes.sort(key=lambda h: h[3])
    return holes


def _project(p, axis):
    return tuple(p[k] for k in range(3) if k != axis)


def _wall_thickness(faces, normals, excluded=None):
    """Estimate minimum material thickness by casting inward rays from boundary faces."""
    excluded = excluded or set()
    prepared = []
    for loops, n in zip(faces, normals):
        axis = max(range(3), key=lambda k: abs(n[k]))
        projected = [[_project(p, axis) for p in loop] for loop in loops]
        pts = [p for loop in loops for p in loop]
        lo = tuple(min(p[k] for p in pts) for k in range(3))
        hi = tuple(max(p[k] for p in pts) for k in range(3))
        prepared.append((loops[0][0], n, axis, projected, lo, hi))

    # Sample large faces first. Small tessellation facets of a curved surface are
    # represented by a distributed subset to keep verification responsive.
    order = sorted(
        (i for i in range(len(faces)) if i not in excluded),
        key=lambda i: -sum(abs(c) for c in newell(faces[i][0])),
    )
    if len(order) > 96:
        large = order[:48]
        rest = order[48:]
        step = len(rest) / 48.0
        order = large + [rest[int(k * step)] for k in range(48)]

    minimum = math.inf
    for i in order:
        loops, n = faces[i], normals[i]
        _, _, axis, projected, _, _ = prepared[i]
        samples = []
        outer = loops[0]
        centroid = tuple(sum(p[k] for p in outer) / len(outer) for k in range(3))
        samples.append(centroid)

        chosen = None
        for p in samples:
            uv = _project(p, axis)
            if point_in_loops(uv[0], uv[1], projected):
                chosen = p
        if chosen is None:
            for k, a in enumerate(outer):
                b = outer[(k + 1) % len(outer)]
                edge = sub(b, a)
                el = math.sqrt(dot(edge, edge))
                if el == 0:
                    continue
                inward = cross(n, tuple(c / el for c in edge))
                mid = tuple((a[j] + b[j]) / 2 for j in range(3))
                for offset in (0.01 * el, 0.1 * el, 0.001):
                    p = tuple(mid[j] + offset * inward[j] for j in range(3))
                    uv = _project(p, axis)
                    if point_in_loops(uv[0], uv[1], projected):
                        chosen = p
                        break
                if chosen is not None:
                    break
        if chosen is None:
            continue

        direction = tuple(-c for c in n)
        for j, (p0, fn, ax, proj, lo, hi) in enumerate(prepared):
            if j == i or j in excluded:
                continue
            denom = dot(direction, fn)
            if denom <= 1e-8:
                continue
            t = dot(sub(p0, chosen), fn) / denom
            if t <= 1e-5 or t >= minimum:
                continue
            hit = tuple(chosen[k] + t * direction[k] for k in range(3))
            if any(hit[k] < lo[k] - 1e-5 or hit[k] > hi[k] + 1e-5 for k in range(3)):
                continue
            uv = _project(hit, ax)
            if point_in_loops(uv[0], uv[1], proj):
                minimum = t
    return None if not math.isfinite(minimum) else round(minimum, 4)


def parse_step_ap214(step_text: str) -> dict[str, Any]:
    """Read a STEP solid and compute its geometry from the boundary representation."""
    return copy.deepcopy(_parse_cached(step_text))


@lru_cache(maxsize=256)
def _parse_cached(step_text: str) -> dict[str, Any]:
    stripped = step_text.strip()
    schema_valid = (
        stripped.startswith("ISO-10303-21;")
        and "HEADER;" in stripped
        and "DATA;" in stripped
        and stripped.endswith("END-ISO-10303-21;")
    )
    if not schema_valid:
        return _empty(False, "invalid ISO-10303-21 structure")
    try:
        entities = _Parser(stripped).entities()
        faces, planes = _read_faces(entities)
        volume = mesh_volume(faces)
        if not math.isfinite(volume) or volume <= 0:
            raise ValueError("solid volume must be positive")
        normals = [_unit(newell(f[0])) for f in faces]
        holes = _detect_holes(faces, normals)
        hole_faces = {i for h in holes for i in h[4]}
        wall = _wall_thickness(faces, normals, hole_faces)
    except (ValueError, TypeError, IndexError, KeyError, OverflowError, RecursionError, ZeroDivisionError) as exc:
        return _empty(True, str(exc) or "invalid STEP geometry")

    pts = {p for f in faces for loop in f for p in loop}
    bounds = [(min(p[k] for p in pts), max(p[k] for p in pts)) for k in range(3)]
    bbox = {}
    for k, name in enumerate("xyz"):
        bbox[f"{name}_min"] = round(bounds[k][0], 6)
        bbox[f"{name}_max"] = round(bounds[k][1], 6)

    cylinders = [
        {"name": f"HOLE_{i}", "radius_mm": h[2], "diameter_mm": 2.0 * h[2]}
        for i, h in enumerate(holes)
    ]
    return {
        "schema_valid": True,
        "geometry_valid": True,
        "geometry_error": None,
        "point_count": len(pts),
        "plane_count": planes,
        "face_count": len(faces),
        "solid_count": 1,
        "cylinders": cylinders,
        "hole_centers": [(h[0], h[1]) for h in holes],
        "bbox_mm": bbox,
        "extents_mm": [round(hi - lo, 6) for lo, hi in bounds],
        # Compatibility name retained for existing API clients; computed from faces.
        "analytical_volume_mm3": round(volume, 4),
        "volume_mm3": round(volume, 4),
        "wall_thickness_mm": wall,
    }
