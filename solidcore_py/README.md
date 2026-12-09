# solidcore_py

Python bindings to [solidcore](https://github.com/tangency-labs/solidcore), a boundary
representation (B-rep) solid modelling kernel in safe Rust, shaped as the kernel interface of
build123d. The package is the only place build123d's topology layer reaches the kernel.

Status: experimental. solidcore's own API is experimental (0.0.x); this binding pins one commit
of it (`SOLIDCORE_REVISION`) and moves on deliberately.

## What it offers

- `Body`: an immutable solid or sheet. Every operation copies its operands, so a value never
  changes under its holder. `Body.moved(matrix)` is O(1): the placement is applied when an
  operation first needs real coordinates, then cached. Volume, area and centre of mass of a
  rigidly placed body are read from the shared, unplaced body.
- Primitives: `make_box`, `make_cylinder`, `make_cone`, `make_sphere`, `make_torus`,
  `make_wedge`, each with an optional placement.
- Booleans: `fuse` (any number), `cut`, `intersect`; an empty `cut` or `intersect` is `None`.
- Sub-shape views: `Face`, `Edge`, `Vertex`, `Shell`, each a (body, index) handle that hashes and
  compares by body identity and index, with adjacency both ways, loops, and extraction of a face
  as a sheet body (`Face.to_sheet`, the kernel's `trim::remove_faces`, made once per face) and of
  an edge as a free `Curve` (`Edge.to_curve`).
- Profiles: `Curve.line`, `Curve.circle`, `extrude` (a closed planar profile into a solid) and
  `planar_face` (a sheet of the faces closed loops bound). Profile curves are lines, circular
  arcs and whole splines; an ellipse, polyline or trimmed spline raises `KernelGapError`.
- Measures: volume, area, centre of mass and inertia, bounding boxes, face area and centroid,
  edge length, point, tangent and normal evaluation, closest points and distances, point
  classification.
- Recognised geometry: `Face.surface_type()` and `Edge.curve_type()` say what a surface or curve
  is (plane, cylinder, cone, sphere, torus; line, circle, ellipse) whatever the storage, with its
  numbers, using the kernel's recogniser for NURBS-stored geometry. Recognition holds within the
  tolerance asked (default 1e-6); `exact` says whether it holds to rounding.
- Validity: `Body.check()` returns the kernel's validity report as data.
- Tessellation: `tessellate(body, tolerance)` returns positions, normals, triangles grouped by
  face, and a polyline per edge.
- Exchange: `export_step` and `import_step` (bodies placed where a file's assembly puts them),
  `Body.to_smb` / `Body.from_smb` (the kernel's native format; `Body` pickles through it) and the
  B-rep record as JSON.
- Blends and shell: `fillet`, `chamfer` and `shell` by edge and face views.
- Solids from profiles: `extrude` (drafted, both ways, walls only), `revolve`, `loft` (smooth or
  ruled, end conditions), `loft_to_point`, `loft_rails`, `sweep` (rotation-minimising, fixed or
  upright about an up direction), `sweep_controlled` (twist, end scale, orientation, rails,
  helix pieces), `sweep_stations` (a profile placed by affine maps) and `screw_sweep`. A profile
  curve goes to the kernel exactly as it is: an ellipse or a spline cut to its interval, a
  polyline as its segments.
- Modelling: `boolean` (fuse, cut, intersect with any number of tools, optionally proved),
  `thicken`, `offset_solid` (round or extended joins), `offset_sheet`, `offset_faces`,
  `hollow`, `draft`, `split` (by a plane) and `split_by_sheet`, `section` (a sheet of the
  section regions) and `section_curves`, `imprint`, `mirror`, `scale` (uniform or per axis) and
  `transformed`.
- More blends: `blend` (a size per edge; round, G2 round, chord-sized round, chamfer; how
  rounds turn and chamfers close at corners; setbacks), `chamfer_sides` (two distances or a
  distance and an angle), `fillet_variable` (a radius law along an edge) and `largest_blend`.
- History: modelling operations given `history=True` also return a `History`: for each face
  and edge of the result, what became of it (`kept`, `modified`, `split`, `merged`,
  `generated`) and which operand faces and edges it came from, from the provenance the kernel
  carries through its edits; for the offset family, which face is the offset of which and which
  wall was made along which edge; for a controlled sweep, which wall was swept from which
  profile curve. Vertices have no history.
- Repair and contact: `sew`, `gather`, `stitch_faces`, `open_edges`, `merge_faces`,
  `heal_body`, `boundary_distance` (a certified bracket) and `meets`.

Placements are 4×4 matrices acting on column vectors, `p' = M @ (x, y, z, 1)`.

## Errors are data

A failure raises a subclass of `KernelError` chosen by what a caller can do about it:
`KernelArgumentError` (also a `ValueError`), `KernelRefusalError`, `KernelGapError` (also a
`NotImplementedError`: the kernel does not support the request), `KernelDefectError` and
`EmptyResultError`. The exception carries the kernel's description as attributes: `kind`,
`code`, `routine`, `error_class`, `remedy` and, for a size that does not fit, `fit` (the size that
builds, what it measures and which way the bound goes).

```python
import solidcore_py as sc

box = sc.make_box(10, 10, 10)
try:
    sc.fillet(box, box.edges(), 6.0)
except sc.KernelRefusalError as e:
    print(e.kind, e.remedy, e.fit)  # the largest radius that fits, where the kernel finds it
```

## Threads

Every kernel call releases the interpreter. solidcore's session runs calls on different bodies
at once, each on a kernel of its own, so Python threads working on different bodies run in
parallel.

## Building

```sh
pip install maturin
maturin develop --release
pytest tests
```

A clean release build compiles solidcore too: one of its crates takes about 8 GB of memory on its
own, so with little memory build with `CARGO_BUILD_JOBS=1`.

## Licences

Apache-2.0. The wheel ships solidcore's `LICENSE`, `NOTICE` and `ATTRIBUTION.md` (in
`licenses/`). Parts of `src/body.rs`, `src/topology.rs`, `src/mesh.rs` and `src/step.rs` are
derived from [solidfunc](https://github.com/DavidMStraub/solidfunc) (MIT, notice in
`licenses/solidfunc-LICENSE`).
