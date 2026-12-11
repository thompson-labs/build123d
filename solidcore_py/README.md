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
  `planar_face` (a sheet of the faces closed loops bound). Lines and circular arcs go to the
  kernel as they are; `planar_face` takes any other curve as its exact NURBS form over its
  interval, `extrude` as described under solids from profiles below.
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

## Files and exchange

- STEP assemblies: a `StepNode` is a product with its own bodies (`StepBody`: a body with a
  name, a colour, colours of single faces and a layer) and placed children; a node used as a
  child more than once is one product with several occurrences. `export_step_assembly` writes
  the tree as AP242 (bodies sharing a kernel body under rigid placements are written once and
  placed), and `import_step_assembly` reads it back with names, colours and placements, one
  node per product and one kernel body per solid. Lengths are millimetres; a file in other units
  is read in millimetres.
- Meshes for files and display: `mesh` and `mesh_many` give flat buffers for
  `numpy.frombuffer`, per face (normals and, on request, surface parameters) or welded (one
  vertex wherever faces meet, closed for a closed body), from the display mesher or from the
  slower constrained-Delaunay mesh path. A body placed several times is meshed once.
  `body_from_mesh` fits a solid to a closed triangle mesh.
- Drawings: `hidden_lines` is the kernel's exact orthographic hidden-line removal on a scene of
  bodies; each line comes in pieces of one visibility, as screen segments (lines, arcs, conic
  and cubic Béziers) with how exactly they stand for the projected curve. `silhouettes` gives
  the outlines of curved faces. `dxf_entities` turns segments into DXF lines, circles, arcs,
  ellipses, splines and bulged polylines.
- Pickling: a body pickles as its kernel body's `.smb` bytes and its pending placement, a
  `Curve` as compact bytes.

## Curves, wires and planar profiles

- `Curve` values are a record curve over an interval, so `trimmed`, `split_at` and `reversed`
  are new intervals of the same curve (a reversal reads the record the other way). Where an
  operation takes whole curves, the kernel makes one that ends where the interval ends:
  `to_nurbs` gives it (a spline cut by knot insertion, a conic or polyline trimmed by the kernel
  and read back as its exact NURBS form).
- Constructors: arcs (`arc_about`, `arc_through`, `circle_through`, `tangent_arc`), `ellipse`, `bspline` and
  `bezier` (rational with weights), `cv_curve`, `interpolate` (end tangents), `approximate`,
  `helix` (the kernel's fitted B-spline, within a tolerance), `parabola`, `hyperbola` (exact
  rational quadratics), `polyline`.
- Edits and queries: `extended`, `joined`, `offset_planar`, `is_closed`, `bounding_box`,
  `plane`, `samples_at_fractions`, `deviation`, `intersections` (with another curve, over both
  intervals), `plane_intersections`, `project_to_face` (along a direction or square to the
  surface).
- `Wire`: an ordered chain of curves, each turned to run on from the one before, built in the
  order given or sorted by nearest ends within a gap tolerance. Length, points and tangents by
  arc length across the chain, closest point, plane, `offset_2d` (the kernel's offset of the
  whole chain, round, extended or chamfered corners, inside or outside of a closed wire),
  `fillet_2d` and `chamfer_2d` at chosen corners, `to_curve` (one joined spline).
- Faces: `make_face` (planar, with holes, any curve kind), `face_on_surface` (a face on the
  surface of a body's face bounded by loops on it), `boolean2d` (fuse, cut, intersect of planar
  sheets), `offset_profile` (the faces of a closed profile offset), `ruled_surface`,
  `boundary_surface` (Coons or n-sided), `gordon_surface`, `plane_of`.
- `tangent_circles`: the circles of a given radius tangent to two curves or through points,
  their centres where the kernel's offsets by the radius cross.
- Not offered yet, as the kernel has no operation for them: circles tangent to three curves,
  lines tangent to curves, the minimum distance between two free curves, a curve's
  centroid, interpolation through points with a tangent at every point, given parameters or a
  periodic closure, and a rotation-minimising frame at a parameter.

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

## The kernel's fixes

solidcore has opt-in fixes of defects in the behaviour it reproduces, each off by default in the
kernel and named by its `UpstreamFixes` flag (`fix_names()` lists them). The binding turns every
one on when it is loaded, as the kernel's own application runs: a circular arc extruded square to
its plane is a cylinder, a chamfer round a circle is a cone, a round on a sphere is exact. The
setting is the session's: it holds for calls from every thread.

- `SOLIDCORE_FIXES`, read when the package is imported, chooses others: comma-separated words
  read in order, `all`, `none`, a fix's name to turn it on or `-name` to turn it off; a list
  starting with `-name` starts from all of them. An unknown name fails the import.
- `set_fixes(names)` runs the kernel with exactly the fixes named from the next call on (a
  `ValueError` for an unknown name, which changes nothing); `fixes()` gives those on now.

```python
import solidcore_py as sc

sc.set_fixes([n for n in sc.fix_names() if n != "keep_exact_pcurves"])
```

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
