"""Triangulate planar faces, including faces with holes, for rendering."""

from __future__ import annotations

import math

from agentic_cad.mesh import cross, dot, newell, point_in_loops, sub


def _unit(v):
    n = math.sqrt(dot(v, v))
    return tuple(x / n for x in v)


def _o(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _area(loop):
    return sum(
        loop[i][0] * loop[(i + 1) % len(loop)][1]
        - loop[(i + 1) % len(loop)][0] * loop[i][1]
        for i in range(len(loop))
    ) / 2.0


def triangulate(face):
    """Return 3D triangles whose total area equals that of the planar face."""
    n = _unit(newell(face[0]))
    origin = face[0][0]
    u = _unit(sub(face[0][1], origin))
    v = cross(n, u)

    def project(p):
        d = sub(p, origin)
        return (dot(d, u), dot(d, v))

    loops = []
    for i, loop in enumerate(face):
        pts = [(project(p), tuple(p)) for p in loop]
        if (i == 0 and _area([p[0] for p in pts]) < 0) or (
            i > 0 and _area([p[0] for p in pts]) > 0
        ):
            pts.reverse()
        loops.append(pts)

    if len(loops) == 1 and len(loops[0]) == 3:
        return [[p[1] for p in loops[0]]]

    original = [[p[0] for p in loop] for loop in loops]
    poly = list(loops[0])
    holes = sorted(loops[1:], key=lambda h: max(p[0][0] for p in h), reverse=True)

    def on_segment(a, b, p):
        return (
            abs(_o(a, b, p)) < 1e-7
            and min(a[0], b[0]) - 1e-7 <= p[0] <= max(a[0], b[0]) + 1e-7
            and min(a[1], b[1]) - 1e-7 <= p[1] <= max(a[1], b[1]) + 1e-7
        )

    def intersects(a, b, c, d):
        if a in (c, d) or b in (c, d):
            # Shared endpoints are allowed unless the segments overlap along a line.
            other = b if a in (c, d) else a
            shared = a if a in (c, d) else b
            rest = d if c == shared else c
            if abs(_o(shared, other, rest)) < 1e-7:
                return (other[0] - shared[0]) * (rest[0] - shared[0]) + (
                    other[1] - shared[1]
                ) * (rest[1] - shared[1]) > 0
            return False
        o1, o2, o3, o4 = _o(a, b, c), _o(a, b, d), _o(c, d, a), _o(c, d, b)
        if ((o1 > 0 and o2 < 0) or (o1 < 0 and o2 > 0)) and (
            (o3 > 0 and o4 < 0) or (o3 < 0 and o4 > 0)
        ):
            return True
        return (
            on_segment(a, b, c)
            or on_segment(a, b, d)
            or on_segment(c, d, a)
            or on_segment(c, d, b)
        )

    for hi, hole in enumerate(holes):
        # Prefer the rightmost hole vertex, then try others if needed.
        order = sorted(range(len(hole)), key=lambda k: hole[k][0][0], reverse=True)
        found = None
        for k in order:
            h = hole[k][0]
            options = sorted(
                range(len(poly)),
                key=lambda j: (poly[j][0][0] - h[0]) ** 2 + (poly[j][0][1] - h[1]) ** 2,
            )
            for j in options:
                p = poly[j][0]
                blocked = False
                for loop in [poly] + holes[hi:]:
                    for e in range(len(loop)):
                        if intersects(h, p, loop[e][0], loop[(e + 1) % len(loop)][0]):
                            blocked = True
                            break
                    if blocked:
                        break
                if blocked:
                    continue
                if all(
                    point_in_loops(
                        h[0] + (p[0] - h[0]) * t,
                        h[1] + (p[1] - h[1]) * t,
                        original,
                    )
                    for t in (0.1, 0.5, 0.9)
                ):
                    found = (j, k)
                    break
            if found:
                break
        if not found:
            raise ValueError("could not connect a hole to its outer face")
        j, k = found
        ring = hole[k:] + hole[:k]
        poly = poly[: j + 1] + ring + [ring[0], poly[j]] + poly[j + 1 :]

    triangles = []
    eps = 1e-8
    while len(poly) > 3:
        clipped = False
        for i in range(len(poly)):
            a, b, c = poly[i - 1], poly[i], poly[(i + 1) % len(poly)]
            area = _o(a[0], b[0], c[0])
            if area <= eps:
                continue
            inside = False
            for p in poly:
                q = p[0]
                if q == a[0] or q == b[0] or q == c[0]:
                    continue
                if (
                    _o(a[0], b[0], q) >= -eps
                    and _o(b[0], c[0], q) >= -eps
                    and _o(c[0], a[0], q) >= -eps
                ):
                    inside = True
                    break
            if not inside:
                triangles.append([a[1], b[1], c[1]])
                del poly[i]
                clipped = True
                break
        if clipped:
            continue

        # Remove redundant collinear or repeated vertices.
        for i in range(len(poly)):
            a, b, c = poly[i - 1], poly[i], poly[(i + 1) % len(poly)]
            if abs(_o(a[0], b[0], c[0])) <= eps:
                del poly[i]
                clipped = True
                break
        if not clipped:
            raise ValueError("could not triangulate face")

    if len(poly) == 3:
        if abs(_o(poly[0][0], poly[1][0], poly[2][0])) > eps:
            triangles.append([p[1] for p in poly])
    return triangles
