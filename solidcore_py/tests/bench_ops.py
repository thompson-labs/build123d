# SPDX-License-Identifier: Apache-2.0
"""Wall times of a few binding calls: `python tests/bench_ops.py [--rims]`.

`--rims` adds chamfers and fillets of the top rims of plates with 4, 16 and 64 holes.
"""

from __future__ import annotations

import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import solidcore_py as sc


def translation(x: float, y: float, z: float) -> list[list[float]]:
    return [[1, 0, 0, x], [0, 1, 0, y], [0, 0, 1, z], [0, 0, 0, 1]]


def timed(label: str, f, repeat: int = 3):
    best = math.inf
    out = None
    for _ in range(repeat):
        t = time.perf_counter()
        out = f()
        best = min(best, time.perf_counter() - t)
    print(f"{label:<48} {best * 1000:9.2f} ms")
    return out


def holed_plate(n: int) -> sc.Body:
    plate = sc.make_box(10 * n, 10 * n, 5)
    holes = [
        sc.make_cylinder(2, 5, placement=translation(5 + 10 * i, 5 + 10 * j, 0))
        for i in range(n)
        for j in range(n)
    ]
    return sc.cut(plate, sc.fuse(*holes))


def top_rims(body: sc.Body) -> list[sc.Edge]:
    return [
        e
        for e in body.edges()
        if e.curve_type().kind == "circle" and e.point_at(e.interval[0])[2] > 4
    ]


def rims() -> None:
    for n in (2, 4, 8):
        plate = holed_plate(n)
        edges = top_rims(plate)
        timed(f"chamfer {len(edges)} circular rims 0.5", lambda: sc.chamfer(plate, edges, 0.5), repeat=1)
        timed(f"fillet {len(edges)} circular rims 0.5", lambda: sc.fillet(plate, edges, 0.5), repeat=1)


def threads() -> None:
    def work(i: int) -> float:
        b = sc.make_box(10, 10, 10, placement=translation(20 * i, 0, 0))
        r = sc.cut(b, sc.make_sphere(4, placement=translation(20 * i + 5, 5, 10)))
        return sc.fillet(r, list(r.edges())[:4], 0.5).volume()

    timed("8 jobs one after another", lambda: [work(i) for i in range(8)], repeat=1)
    with ThreadPoolExecutor(8) as pool:
        timed("8 jobs on 8 threads", lambda: list(pool.map(work, range(8))), repeat=1)


def main() -> None:
    box = timed("make_box", lambda: sc.make_box(10, 10, 10))
    cyl = sc.make_cylinder(2, 10, placement=translation(5, 5, 0))
    timed("make_sphere", lambda: sc.make_sphere(5))
    timed("volume (box)", lambda: box.volume())
    timed("moved (lazy, x1000)", lambda: [box.moved(translation(i, 0, 0)) for i in range(1000)])
    timed("moved + bounding_box (applies placement)", lambda: box.moved(translation(1, 0, 0)).bounding_box())
    timed("moved + volume (rigid: no copy)", lambda: box.moved(translation(1, 0, 0)).volume())
    timed("cut box - cylinder", lambda: sc.cut(box, cyl))
    plate = sc.make_box(100, 100, 5)
    holes = [sc.make_cylinder(1, 5, placement=translation(5 + 10 * i, 5 + 10 * j, 0)) for i in range(10) for j in range(10)]
    timed("cut plate - 100 holes (tools united first)", lambda: sc.cut(plate, *holes), repeat=1)
    timed("fuse 100 cylinders, then cut", lambda: sc.cut(plate, sc.fuse(*holes)), repeat=1)
    timed("faces() of a 100-hole plate (topology)", lambda: sc.cut(plate, *holes[:10]).faces(), repeat=1)
    timed("fillet one box edge r=2", lambda: sc.fillet(box, [box.edges()[0]], 2))
    timed("fillet all box edges r=1", lambda: sc.fillet(box, list(box.edges()), 1))
    timed("chamfer all box edges 1", lambda: sc.chamfer(box, list(box.edges()), 1))
    r = sc.cut(box, cyl)
    timed("fillet circular rim r=0.5", lambda: sc.fillet(r, [e for e in r.edges() if e.curve_type().kind == "circle"], 0.5))
    timed("shell box", lambda: sc.shell(box, [box.faces()[0]], -1))
    timed("tessellate cylinder 0.01", lambda: sc.tessellate(cyl, 0.01))
    timed("check (geometry)", lambda: r.check())
    timed("surface_type x faces", lambda: [f.surface_type() for f in r.faces()])
    timed("to_smb / from_smb", lambda: sc.Body.from_smb(r.to_smb()))
    timed("export_step / import_step", lambda: sc.import_step(sc.export_step([("r", r)])))


if __name__ == "__main__":
    main()
    threads()
    if "--rims" in sys.argv:
        rims()
