"""Closed, oriented boundary meshes for the supported parametric part families.

Curved surfaces are tessellated with planar facets. Every face is a list of loops;
the first loop is the outer boundary and the remaining loops are inner boundaries.
Loops follow the right-hand rule with respect to the outward normal.
"""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass, field

from agentic_cad.cad_kernel import PartSpec

SEGMENTS = 32
Point = tuple[float, float, float]


class GeometryError(ValueError):
    """The requested specification cannot be exported as a closed solid."""


def sub(a, b):
    return tuple(x - y for x, y in zip(a, b))


def dot(a, b):
    return sum(x * y for x, y in zip(a, b))


def cross(a, b):
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def newell(loop):
    x = y = z = 0.0
    for i, a in enumerate(loop):
        b = loop[(i + 1) % len(loop)]
        x += (a[1] - b[1]) * (a[2] + b[2])
        y += (a[2] - b[2]) * (a[0] + b[0])
        z += (a[0] - b[0]) * (a[1] + b[1])
    return (x / 2.0, y / 2.0, z / 2.0)


def point_in_loops(u: float, v: float, loops) -> bool:
    inside = False
    for loop in loops:
        for i, a in enumerate(loop):
            b = loop[(i + 1) % len(loop)]
            if (a[1] > v) != (b[1] > v):
                hit = a[0] + (v - a[1]) * (b[0] - a[0]) / (b[1] - a[1])
                if u < hit:
                    inside = not inside
    return inside


def segment_distance(px, py, ax, ay, bx, by) -> float:
    dx, dy = bx - ax, by - ay
    ll = dx * dx + dy * dy
    t = 0.0 if ll == 0 else max(0.0, min(1.0, ((px - ax) * dx + (py - ay) * dy) / ll))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


@dataclass
class Face:
    loops: list[list[Point]]
    name: str = ""


@dataclass
class Mesh:
    faces: list[Face] = field(default_factory=list)

    def add(self, loops, name: str = "") -> None:
        self.faces.append(Face([[tuple(p) for p in loop] for loop in loops], name))


def family_boxes(spec: PartSpec):
    L, W, H, t = spec.length_mm, spec.width_mm, spec.height_mm, spec.wall_thickness_mm
    f = spec.family
    if f == "flanged_plate":
        return [(0, L, 0, W, 0, H)]
    if f == "l_bracket":
        return [
            (0, L, 0, W, 0, min(t, H)),
            (0, min(t, L), 0, W, 0, H),
        ]
    if f == "clevis_lug":
        e = min(t, W / 3.0)
        return [
            (0, 0.4 * L, 0, W, 0, H),
            (0.4 * L, L, 0, e, 0, H),
            (0.4 * L, L, W - e, W, 0, H),
        ]
    if f == "ribbed_housing":
        if 2 * t >= L or 2 * t >= W or t >= H:
            return [(0, L, 0, W, 0, H)]
        return [
            (0, L, 0, W, 0, t),
            (0, t, 0, W, 0, H),
            (L - t, L, 0, W, 0, H),
            (0, L, 0, t, 0, H),
            (0, L, W - t, W, 0, H),
        ]
    raise GeometryError(f"unsupported box family: {f}")


def _rounded(p):
    return tuple(round(float(c), 6) + 0.0 for c in p)


def _box_mesh(spec: PartSpec) -> Mesh:
    boxes = [tuple(round(float(c), 6) for c in b) for b in family_boxes(spec)]
    axes = [sorted({b[2 * k + j] for b in boxes for j in (0, 1)}) for k in range(3)]
    nx, ny, nz = (len(a) - 1 for a in axes)

    occupied = set()
    for i in range(nx):
        for j in range(ny):
            for k in range(nz):
                c = (
                    (axes[0][i] + axes[0][i + 1]) / 2,
                    (axes[1][j] + axes[1][j + 1]) / 2,
                    (axes[2][k] + axes[2][k + 1]) / 2,
                )
                if any(
                    b[0] < c[0] < b[1] and b[2] < c[1] < b[3] and b[4] < c[2] < b[5]
                    for b in boxes
                ):
                    occupied.add((i, j, k))

    groups = defaultdict(list)
    for cell in sorted(occupied):
        for axis in range(3):
            u, v = (axis + 1) % 3, (axis + 2) % 3
            for sign in (-1, 1):
                nb = list(cell)
                nb[axis] += sign
                if tuple(nb) in occupied:
                    continue
                plane = cell[axis] + (1 if sign > 0 else 0)
                quad = []
                for du, dv in ((0, 0), (1, 0), (1, 1), (0, 1)):
                    idx = [0, 0, 0]
                    idx[axis] = plane
                    idx[u] = cell[u] + du
                    idx[v] = cell[v] + dv
                    quad.append(tuple(axes[k][idx[k]] for k in range(3)))
                if sign < 0:
                    quad.reverse()
                groups[(axis, sign, plane)].append(quad)

    mesh = Mesh()
    for key in sorted(groups):
        quads = groups[key]
        edge_owner = {}
        for qi, q in enumerate(quads):
            for a in range(4):
                edge_owner[(q[a], q[(a + 1) % 4])] = qi

        parent = list(range(len(quads)))

        def find(a):
            while parent[a] != a:
                parent[a] = parent[parent[a]]
                a = parent[a]
            return a

        for (a, b), qi in edge_owner.items():
            other = edge_owner.get((b, a))
            if other is not None:
                parent[find(qi)] = find(other)

        components = defaultdict(list)
        for qi in range(len(quads)):
            components[find(qi)].append(qi)

        axis, sign, _ = key
        normal = [0, 0, 0]
        normal[axis] = sign
        for comp in components.values():
            edges = set()
            for qi in comp:
                q = quads[qi]
                for a in range(4):
                    edges.add((q[a], q[(a + 1) % 4]))
            boundary = {(a, b) for a, b in edges if (b, a) not in edges}
            outgoing = defaultdict(list)
            for a, b in sorted(boundary):
                outgoing[a].append(b)
            loops = []
            while outgoing:
                start = next(iter(outgoing))
                loop = [start]
                cur = start
                while True:
                    choices = outgoing.get(cur)
                    if not choices or len(choices) != 1:
                        raise GeometryError("non-manifold boundary in part geometry")
                    nxt = choices.pop()
                    del outgoing[cur]
                    if nxt == start:
                        break
                    loop.append(nxt)
                    cur = nxt
                loops.append(loop)
            loops.sort(key=lambda lp: -dot(newell(lp), normal))
            mesh.add(loops)
    return mesh


def _circle(h, n=SEGMENTS):
    r = h.diameter_mm / 2.0
    return [
        (
            h.x_mm + r * math.cos(2 * math.pi * i / n),
            h.y_mm + r * math.sin(2 * math.pi * i / n),
        )
        for i in range(n)
    ]


def _filleted_plate(spec: PartSpec) -> Mesh:
    L, W, H, r = spec.length_mm, spec.width_mm, spec.height_mm, spec.fillet_radius_mm
    if 2 * r >= min(L, W):
        raise GeometryError("fillet radius must be less than half the plate length and width")
    outline = []
    corners = (
        (L - r, r, -90.0),
        (L - r, W - r, 0.0),
        (r, W - r, 90.0),
        (r, r, 180.0),
    )
    steps = SEGMENTS // 4
    for cx, cy, start in corners:
        for j in range(steps + 1):
            a = math.radians(start + 90.0 * j / steps)
            outline.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    bottom = [(x, y, 0.0) for x, y in outline]
    top = [(x, y, H) for x, y in outline]
    mesh = Mesh()
    mesh.add([list(reversed(bottom))])
    mesh.add([top])
    for i in range(len(outline)):
        j = (i + 1) % len(outline)
        mesh.add([[bottom[i], bottom[j], top[j], top[i]]])
    return mesh


def _cut_prismatic_holes(mesh: Mesh, spec: PartSpec) -> None:
    holes = spec.holes
    for i, h in enumerate(holes):
        r = h.diameter_mm / 2.0
        for j in range(i):
            o = holes[j]
            if math.hypot(h.x_mm - o.x_mm, h.y_mm - o.y_mm) <= r + o.diameter_mm / 2.0:
                raise GeometryError(f"hole[{i}] overlaps or touches hole[{j}]")

        hits = []
        for face in mesh.faces:
            n = newell(face.loops[0])
            length = math.sqrt(dot(n, n))
            if length == 0 or abs(abs(n[2] / length) - 1.0) > 1e-8:
                continue
            loops2 = [[(p[0], p[1]) for p in lp] for lp in face.loops]
            if not point_in_loops(h.x_mm, h.y_mm, loops2):
                continue
            for lp in loops2:
                for k, a in enumerate(lp):
                    b = lp[(k + 1) % len(lp)]
                    if segment_distance(h.x_mm, h.y_mm, a[0], a[1], b[0], b[1]) <= r + 1e-6:
                        raise GeometryError(
                            f"hole[{i}] crosses a boundary or another feature of the part"
                        )
            hits.append((face.loops[0][0][2], 1 if n[2] > 0 else -1, face))

        hits.sort(key=lambda item: item[0])
        if len(hits) != 2 or hits[0][1] != -1 or hits[1][1] != 1:
            raise GeometryError(f"hole[{i}] does not pass through a single region of material")
        z0, _, bottom_face = hits[0]
        z1, _, top_face = hits[1]
        circle = _circle(h)
        bottom = [(x, y, z0) for x, y in circle]
        top = [(x, y, z1) for x, y in circle]
        bottom_face.loops.append(list(bottom))
        top_face.loops.append(list(reversed(top)))
        for k in range(len(circle)):
            m = (k + 1) % len(circle)
            mesh.add([[bottom[m], bottom[k], top[k], top[m]]], f"HOLE_{i}")


def _bridge(mesh: Mesh, outer, inner, center, upper: bool, name: str = "") -> None:
    """Triangulate the region between two nested loops, using XY angles around center."""
    cx, cy = center

    def ordered(loop):
        pts = list(loop)
        area = sum(
            pts[i][0] * pts[(i + 1) % len(pts)][1] - pts[(i + 1) % len(pts)][0] * pts[i][1]
            for i in range(len(pts))
        )
        if area < 0:
            pts.reverse()
        angles = [math.atan2(p[1] - cy, p[0] - cx) % (2 * math.pi) for p in pts]
        # Rotate to the vertex with the smallest angle.
        s = min(range(len(pts)), key=lambda i: angles[i])
        pts = pts[s:] + pts[:s]
        angles = angles[s:] + angles[:s]
        return pts, angles

    O, ao = ordered(outer)
    I, ai = ordered(inner)
    no, ni = len(O), len(I)

    # Merge the two cyclic angular sequences. Start before both first vertices.
    # Use a common starting angle by creating no extra vertices: walk all events.
    events = []
    for k in range(no):
        events.append((ao[k], 0, k))
    for k in range(ni):
        events.append((ai[k], 1, k))
    events.sort()

    # Current vertex on each loop is the last vertex passed before the next event.
    # Initialize with the last event of each loop (wrapping around).
    oi = no - 1
    ii = ni - 1
    for _, kind, k in events:
        if kind == 0:
            tri = [O[oi], O[k], I[ii]]
            oi = k
        else:
            tri = [O[oi], I[k], I[ii]]
            ii = k
        if not upper:
            tri.reverse()
        mesh.add([tri], name)


def _shaft_mesh(spec: PartSpec) -> Mesh:
    L, W, H = spec.length_mm, spec.width_mm, spec.height_mm
    yc, zc = W / 2.0, H / 2.0
    n = SEGMENTS
    split = 0.6 * L
    radii = (W / 2.0, 0.35 * W)

    def ring_point(x, radius, k):
        a = 2 * math.pi * (k % n) / n
        return (x, yc + radius * math.cos(a), zc + radius * math.sin(a))

    holes = list(enumerate(spec.holes))
    slabs = []
    for section, (a, b) in enumerate(((0.0, split), (split, L))):
        local = []
        for i, h in holes:
            if a <= h.x_mm < b or (section == 1 and h.x_mm == b):
                local.append((i, h))
        local.sort(key=lambda item: item[1].x_mm)
        cuts = []
        for pos, (i, h) in enumerate(local):
            r = h.diameter_mm / 2.0
            left_limit = a if pos == 0 else (local[pos - 1][1].x_mm + h.x_mm) / 2.0
            right_limit = b if pos == len(local) - 1 else (h.x_mm + local[pos + 1][1].x_mm) / 2.0
            margin_l = min(0.5 * r, 0.5 * (h.x_mm - r - left_limit))
            margin_r = min(0.5 * r, 0.5 * (right_limit - h.x_mm - r))
            if margin_l <= 1e-6 or margin_r <= 1e-6:
                raise GeometryError(
                    f"hole[{i}] must lie entirely within one cylindrical section of the shaft"
                )
            cuts.append((h.x_mm - r - margin_l, h.x_mm + r + margin_r, i, h))
        cur = a
        for x0, x1, i, h in cuts:
            if x0 < cur - 1e-9:
                raise GeometryError(f"hole[{i}] overlaps another shaft hole")
            if x0 > cur:
                slabs.append((section, cur, x0, None))
            slabs.append((section, x0, x1, (i, h)))
            cur = x1
        if cur < b:
            slabs.append((section, cur, b, None))

    for i, h in holes:
        if not (0.0 < h.x_mm < L):
            raise GeometryError(f"hole[{i}] is outside the shaft")

    mesh = Mesh()

    def ring(section, x):
        return [ring_point(x, radii[section], k) for k in range(n)]

    mesh.add([list(reversed(ring(0, 0.0)))])
    mesh.add([ring(1, L)])
    mesh.add([ring(0, split), list(reversed(ring(1, split)))])

    for section, x0, x1, hole in slabs:
        A, B = ring(section, x0), ring(section, x1)
        radius = radii[section]
        if hole is None:
            for k in range(n):
                m = (k + 1) % n
                mesh.add([[A[k], A[m], B[m], B[k]]])
            continue

        i, h = hole
        r = h.diameter_mm / 2.0
        # Top half: k = 0 .. n/2. Bottom half: k = n/2 .. n.
        quarter = n // 4
        spread = 0
        for s in range(1, quarter):
            spread = s
            y_left = yc + radius * math.cos(2 * math.pi * (quarter + s) / n)
            y_right = yc + radius * math.cos(2 * math.pi * (quarter - s) / n)
            if y_left < h.y_mm - r - 1e-6 and y_right > h.y_mm + r + 1e-6:
                break
        else:
            raise GeometryError(f"hole[{i}] does not fit within the shaft diameter")

        top_range = set(range(quarter - spread, quarter + spread))
        bottom_center = 3 * quarter
        bottom_range = {(k % n) for k in range(bottom_center - spread, bottom_center + spread)}

        for k in range(n):
            if k in top_range or k in bottom_range:
                continue
            m = (k + 1) % n
            mesh.add([[A[k], A[m], B[m], B[k]]])

        def surface_z(y, upper):
            ks = range(0, n // 2) if upper else range(n // 2, n)
            for k in ks:
                p = ring_point(0.0, radius, k)
                q = ring_point(0.0, radius, k + 1)
                lo, hi = sorted((p[1], q[1]))
                if lo - 1e-9 <= y <= hi + 1e-9 and abs(q[1] - p[1]) > 1e-12:
                    t = (y - p[1]) / (q[1] - p[1])
                    return p[2] + t * (q[2] - p[2])
            raise GeometryError(f"hole[{i}] does not intersect the shaft")

        circle = _circle(h)
        top = [(x, y, surface_z(y, True)) for x, y in circle]
        bottom = [(x, y, surface_z(y, False)) for x, y in circle]

        for upper, center_k in ((True, quarter), (False, bottom_center)):
            ks = [(center_k - spread + j) % n for j in range(2 * spread + 1)]
            outer = [A[k] for k in ks] + [B[k] for k in reversed(ks)]
            _bridge(mesh, outer, top if upper else bottom, (h.x_mm, h.y_mm), upper)

        for k in range(n):
            m = (k + 1) % n
            mesh.add([[bottom[m], bottom[k], top[k], top[m]]], f"HOLE_{i}")
    return mesh


def build_mesh(spec: PartSpec) -> Mesh:
    errors = spec.validate()
    if errors:
        raise GeometryError("; ".join(errors))
    for i, h in enumerate(spec.holes):
        if not (math.isfinite(h.x_mm) and math.isfinite(h.y_mm)):
            raise GeometryError(f"hole[{i}] coordinates must be finite")
    if len(spec.holes) > 64:
        raise GeometryError("at most 64 holes are supported")

    if spec.family == "stepped_shaft":
        if spec.fillet_radius_mm > 0:
            raise GeometryError("fillets are supported only for flanged_plate")
        mesh = _shaft_mesh(spec)
    else:
        if spec.fillet_radius_mm > 0:
            if spec.family != "flanged_plate":
                raise GeometryError("fillets are supported only for flanged_plate")
            mesh = _filleted_plate(spec)
        else:
            mesh = _box_mesh(spec)
        _cut_prismatic_holes(mesh, spec)

    for face in mesh.faces:
        face.loops = [[_rounded(p) for p in loop] for loop in face.loops]
    return mesh


def mesh_volume(faces) -> float:
    """Signed volume by the divergence theorem; faces contain oriented planar loops."""
    total = 0.0
    for face in faces:
        origin = face[0][0]
        for loop in face:
            area = [0.0, 0.0, 0.0]
            for i, a in enumerate(loop):
                b = loop[(i + 1) % len(loop)]
                c = cross(sub(a, origin), sub(b, origin))
                for k in range(3):
                    area[k] += c[k] / 2.0
            total += dot(origin, area) / 3.0
    return total
