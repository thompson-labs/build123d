# Topology on solidcore: design

How build123d's topology classes sit on the `solidcore_py` binding. This is
the contract for code that ports the rest of build123d (curves, sketches,
extrude/revolve/loft/sweep, import and export): read it with
`solidcore_py/python/solidcore_py/_core.pyi`.

Everything kernel-facing goes through `src/build123d/topology/_kernel.py`
(imported as `kernel`). Evaluation of edges, wires and faces is in
`_evaluate.py`. No module of the package imports OCP.

## 1. What `.wrapped` holds

`Shape.wrapped` holds one *kernel value*. The kinds of value, and which
build123d class wraps which:

| Class | `.wrapped` |
|---|---|
| `Solid` | `sc.Body` of kind `"solid"` with one lump (one outer shell, any voids) |
| `Shell` | `sc.Shell` view of a body, or a `"sheet"` `Body` of several faces (a one-face sheet is held by its shell view, see 11) |
| `Face` | `sc.Face` view of a body, or a `"sheet"` `Body` with one face |
| `Wire` | a free `sc.Wire` (an ordered chain of `sc.Curve`s), or a `kernel.Chain` (a tuple of `sc.Edge` views: a face's loop, edges picked from a body) |
| `Edge` | `sc.Edge` view of a body, or a free `sc.Curve` |
| `Vertex` | `sc.Vertex` view of a body, or a `kernel.Point` (a point and a placement) |
| `Compound` (`Part`, `Sketch`, `Curve`) | `kernel.Group`: a tuple of values and a placement; or one bare value (`Part(solid.wrapped)` keeps the body) |
| an empty shape of any class | an empty `Group` (`kernel.empty()`) |

A free `Wire` holds a binding `Wire` and a free `Edge` a binding `Curve`.
Build them with the binding's constructors (`sc.Curve.line`, `.circle`,
`.bspline`, ..., `sc.Wire(curves, tolerance, sequence)`), not with Chains of
curves: `kernel.free_wire(curves)` makes an `sc.Wire` and falls back to a
Chain only when the curves do not connect.

`kernel.kind_of(value)` gives the class name for a value, and
`Shape.cast(value)` builds the shape class for it. A one-face sheet body casts
to `Face`. A body whose solid count is more than one is never wrapped: every
kernel result goes through `kernel.lumps()` (see 6), and several lumps become
a `Part` (a `Group` of solids).

**Empty shapes.** The binding cannot make an empty `Body` (a record with no
shells is refused), so emptiness lives on the Python side: an empty shape
wraps an empty `Group`, which has no sub-shapes and pickles as
`Group((), None)`. A `Group` defines no `__bool__` or `__len__`, so every
value is truthy: `if shape.wrapped:` does not test emptiness. Setting `shape.wrapped = None` stores the empty `Group`.
`Shape.is_empty` is `kernel.is_empty(shape.wrapped)`. Test `shape.is_empty`,
never `wrapped is None`.

**Views** (`sc.Face`, `sc.Edge`, `sc.Vertex`, `sc.Shell`) are what `faces()`,
`edges()`, `vertices()` and `shells()` return. A view is a body plus an index:
cheap, evaluated in the body's placed coordinates, and it knows its
neighbours (`edge.faces()`, `face.loops()`, `vertex.edges()`). Fillet and
chamfer take edge views of the body they act on, and shell takes face views.

**Free values** stand alone: `Body`, `Curve`, `sc.Wire`, `Point`, `Chain`,
`Group`. A `Curve` or an `sc.Wire` has no placement; moving one transforms
it (an `sc.Wire` is rebuilt from its moved curves). A `Point` keeps its base
point and a placement, so `Vertex(1, 2, 3).moved(loc).location` reads back.

**Wires.** `kernel.WIRES = (Chain, sc.Wire)`; use `kernel.wire_edges(value)`
for the edges of either. A face's loops come out as Chains of views (outer
loop first; a cylinder's seam appears twice in its loop). Edge direction
inside a Chain is not stored: `_evaluate.segments(value)` orients each edge
by how it connects to its neighbours (an `sc.Wire` is already ordered).
`Wire(edges)` makes an `sc.Wire` when every edge is a free curve, else a
Chain; a wire inside a wire is flattened.

## 2. How views become standalone shapes

`kernel.to_free(value)` takes a view out of its body:

| View | Becomes |
|---|---|
| `sc.Face` | `face.to_sheet()`, a one-face sheet body (`KernelGapError` for a closed single-face body such as a sphere) |
| `sc.Edge` | `edge.to_curve()` |
| `sc.Vertex` | `kernel.Point`, with the body's placement |
| `sc.Shell` | the body when it has one shell, else the lump holding the shell (`gap("shell-extraction")` if none) |
| `Chain` | `kernel.free_wire` of the free forms of its edges |

The kernel's sheets are open: a closed shell of a solid cannot stand alone
as a sheet, so `kernel.bodies()` of one raises `gap("closed-sheet")`, and
`to_sheet()` of the only face of a closed body (a sphere) raises a
`KernelGapError` from the binding.

This happens where a view has to stand on its own: moving or transforming
it, using it as a boolean operand (`kernel.bodies()`), measuring a distance
from it. Views are not converted eagerly: `Box().faces()[0]` stays a view and
keeps its neighbours until it is moved.

## 3. Placement

The location of a shape is the placement of its value:

- `Body`: `body.placement` (lazy, composes as `new = M @ old`, like OCCT's
  `Moved`). `sc.make_*(placement=...)` bakes one in.
- `Group`: `group.placement`, applied on top of the items' own placements.
  `group.placed_items()` applies it once and caches the result, so sub-shapes
  read twice from one compound are the same values (equal and hashing alike).
- Views: the placement of their body.
- `Point`: `point.placement` on top of `point.base`; `point.xyz` is placed.
- `Curve`, `sc.Wire`, `Chain`: none (identity); moving transforms the
  geometry. A Chain of views is taken out of its body first. The `Edge` or
  `Wire` holding a free value records where it was moved or located to
  (`_curve_placement`), as upstream's edges and wires keep their location:
  `location` reads it back, and `located` moves the geometry from it. A
  new value set through `wrapped` drops it.

`kernel.moved(value, M)` composes, `kernel.located(value, M)` replaces (it is
`moved(inverse(current) @ M)`), and `Shape.move/moved/locate/located` and
`location` go through them. Matrices are 4x4 nested lists;
`shape_core._matrix_of(location)` and `_location_of(matrix)` convert to and
from `Location`.

Transforms that are not rigid (scale, mirror, `transform_geometry`,
`transform_shape`) use `kernel.transformed(value, M)`. As upstream, the
value keeps its location: with placement `P`, the base geometry is
transformed by `P⁻¹ M P` and `P` stays on top, so the placed result is
`M` applied to the placed value and `shape.location` is unchanged (joints
and labels attached to a location stay put). Groups are rebuilt item by
item under the same placement.

## 4. Equality, hash and `is_same`

`kernel.same(a, b)` is the one identity test:

- `Body`, `Group`, `Curve`, `Point`: object identity. Two boxes made the same
  way are different shapes; a moved body is a new body.
- Views: value equality, i.e. same body object and same index.
- `Chain`: tuple equality of its edges.

`Shape.__eq__`, `is_same` and `is_equal` all use it, and `Shape.__hash__` is
`hash(kernel.identity_key(wrapped))`, consistent with it. `copy.copy(shape)`
keeps the same value (the copy is equal); `copy.deepcopy(shape)` gives a new
value with new identity (`shape_core._distinct_copy`). Pickling keeps the
value (bodies pickle with their pending placement).

**Identity carried through operations.** Upstream, a sub-shape an operation
leaves alone is the same TShape in its result, so a face, edge or vertex
collected before a fillet still finds its counterpart in the result by
`is_same`, `==`, `in` or a set or dict. A result here is a new body, so
`kernel.same` compares `kernel.identity_key`s: a view's is (its body's
token, kind, index), unless the operation that made the body recorded it as
kept, when it is the key of the sub-shape it was kept from
(`kernel.carry_identity`). Identity is given once, when the result is made,
before anything can hash it, and never changes; tokens are small objects, so
a key does not hold a body. A solid (and its shell) kept whole carries its
identity too; a wire is the same as another when its edges are.

- `ShapeHistory.from_kernel` carries every face and edge the kernel's record
  calls kept, from one source (booleans, fillet, chamfer, split), and each
  solid kept face for face. Vertices have no record: an end of a kept edge
  is the vertex at the same place at that end of the edge it was kept from.
- Where the kernel merged faces on one surface, the boundary of each merged
  face and every face along it are not carried, as upstream's
  UnifySameDomain rebuilds them; `traced_rebuild` (`clean`, the tidying
  after a boolean) carries an edge only where all its faces are kept and a
  face only where all its edges are.
- A body renamed in place (`_sheets.like_first`) takes over the identity of
  the one it renames (`kernel.carry_renamed`).
- A moved or located body is a new body, so nothing in it is the same as
  before, as upstream (a TShape at another location is not `IsSame`).
- `fillet` and `chamfer` take an edge (and a chamfer's face) of an earlier
  shape that was carried into this one as this one's.
- Not carried: operations the kernel keeps no record of (`shell` and
  `offset` with openings, whose untouched faces upstream keeps; sewing), a
  blend whose record the kernel fails to make, and a vertex none of whose
  edges is kept. A solid made anew (extrude, revolve, loft, sweep) is new
  upstream too; added to or cut from a part, it goes through a boolean,
  which carries the part's untouched sub-shapes. Code that looks for such a sub-shape finds
  nothing, as it would upstream for a rebuilt one.
- `same_key` stays the key of a sub-shape within its own body: the records
  of operations, `kernel.entities`' de-duplication and the like use it, so a
  compound holding a shape and a filleted copy of it lists both copies of
  their shared faces (upstream lists each once).

## 5. GeomType from recognition

`geom_type` comes from the kernel's recognition at
`kernel.GEOM_TYPE_TOLERANCE = 1e-4` (`face.surface_type(tol)`,
`edge.curve_type(tol)`), mapped by `kernel.SURFACE_TYPES` and
`kernel.CURVE_TYPES`:

| kernel kind | GeomType |
|---|---|
| plane, cylinder, cone, sphere, torus | same name |
| revolution | REVOLUTION |
| bspline, blend, sweep | BSPLINE |
| other | OTHER |
| line, circle, ellipse | same name |
| bspline, polyline, intersection | BSPLINE |

The tolerance is coarser than the kernel default so that analytic surfaces
built approximately (a chamfered cylinder rim reads `blend` at 1e-6, `cone`
at 1e-4) classify as upstream does. The recognised parameters (origin, axis,
x axis, radius, minor radius, half angle) are what `Face.radius`,
`axis_of_rotation`, `is_planar`, `Edge.radius` and `arc_center` read.

Always ask through `kernel.curve_type(edge)` and `kernel.surface_type(face)`.
`kernel.curve_type` adds one step: a spline the kernel leaves unrecognised is
compared with the circle through 17 samples, and read as that circle
(`FittedCurveType`, `source == "fitted"`) when every sample is within the
tolerance. Fillet corners come back from the kernel as rational splines that
are exactly circular, and upstream calls them circles. Only curves stored as
lines and circles have a parameter proportional to length
(`kernel.has_constant_speed`).

## 6. Kernel results

Every body the kernel returns is split with `kernel.lumps(body)` (a solid
per lump, voids kept with their lump) before it is wrapped. One lump becomes
a `Solid`, several a `Part` (`three_d._make_3d_result`). Booleans
(`Shape._bool_op(args, tools, "fuse" | "cut" | "intersect")`):

- fuse: everything fused together;
- cut: each argument minus all tools;
- intersect: the fusion of the arguments common with the fusion of the tools.

The kernel's booleans and blends merge coplanar faces themselves, and fuse's
`glue` and `tol` are ignored. `clean()` merges what other builders leave
(an extrusion of collinear edges) with the kernel's `merge_faces`, for
solids and sheets (section 13 has its record, section 11 what else it
joins). Known differences from OCCT that tests meet:

- the order of sub-shapes (a box's vertices, edges and faces come out in
  another order; `filter_by` keeps it);
- chamfer corners: where three chamfered edges meet the kernel makes one
  corner face, OCCT several (a 1x2x3 box chamfered 0.2: 18 faces, OCCT 26);
- a sheet cut leaves faces lying on the tool's boundary, OCCT removes them;
- fillet and chamfer skip seams and edges where the faces meet tangentially
  (OCCT blends nothing there either).

The kernel runs with every one of its opt-in fixes on (`UpstreamFixes`, off
by default in the kernel; the binding turns them all on when it is loaded,
as the kernel's own application runs). `SOLIDCORE_FIXES` chooses others
(`none`, a list of names, or `-name` for all but one) and
`solidcore_py.set_fixes` changes them for every thread; see the binding's
README. What they change that the port meets:

- the wall of a circular arc extruded square to its plane is a cylinder,
  not a surface of extrusion (booleans that failed on such walls, a fuse
  of a slab with a turn of its own profile, now build);
- a chamfer round a circular arc is the cone it is, built instead of
  traced (a rounded outline's chamfer 3-5x faster, a cylinder's rim 18x);
  the boolean shortcut for coaxial circles (`_coaxial_blend`) is then
  slower than the kernel and is used only with that fix off;
- a round between a plane and a sphere is the exact torus (OCCT: a
  B-spline), and a cylinder's end rounded by its own radius a torus with
  no hole, read as the sphere it is;
- a round taller than the wall beside it runs on past the wall's foot to
  the next face (a disc 1 thick rounded 1.5 on its rim); OCCT refuses it;
- the kernel keeps the exact pcurves of faces it makes on a surface's
  parameter rectangle, so a revolve whose profile comes within 2e-6 of
  the axis builds (1e-6 is still refused, `revolve-near-axis`).

## 7. Errors

| Situation | Raised |
|---|---|
| the kernel or this port cannot do it yet | `KernelGapError`, made with `kernel.gap(gap_id, what)`; `error.operation == gap_id` |
| fillet/chamfer refused (`KernelRefusalError`, `KernelError`), or a result that is not valid | `ValueError` as upstream, chained `from` the kernel error |
| a boolean refused | `ValueError`, chained |
| shell/offset/thicken refused | `RuntimeError` as upstream, chained |
| draft refused, or a face it cannot draft | `DraftAngleError` as upstream, chained |
| a method not yet ported meets a kernel value | `KernelGapError` via `kernel.guard_unported` |

`KernelGapError` always propagates: never catch it to fall back to something
else. The default is upstream behaviour (the exception type upstream raises,
with the kernel error as `__cause__`); a strict mode that surfaces the kernel
errors directly can be added later without changing call sites.

Unported code: the classes `Mixin1D`, `Edge`, `Wire`, `Mixin2D`, `Face` and
`Shell` still contain OCP methods. `kernel.guard_unported(cls, gap_id,
ported={...})` wraps every method of the class that is not in `ported` so
that the failure of an OCP call on a kernel value becomes
`KernelGapError(gap_id)` (`"curves"` for 1D, `"faces"` for 2D). What counts
as such a failure: a TypeError about incompatible arguments, an
AttributeError on a kernel value or a `build123d.geometry` object (whose OCP
conversions such as `Vector.to_pnt` and `Plane.wrapped` are gone), and a
TopoDS result reaching `Shape.__init__` (`gap("occt-shape")`). When you port
a method, add its name to the `ported` set at the bottom of the module.

### Gap ids in use

| id | what |
|---|---|
| `curves` | making or editing curves, wires; unported Edge/Wire methods |
| `faces` | making faces (from wires, planes, surfaces); unported Face/Shell methods |
| `sew` | sewing faces into a shell |
| `extrude`, `revolve`, `loft`, `sweep`, `dprism` | the solid builders |
| `revolve-near-axis` | a revolved solid the kernel's check fails because a profile point lies off the axis but within about its edge tolerance of it (OCCT keeps it valid) |
| `text` | text |
| `history` | `Select.LAST` / `Select.NEW` and shape history |
| `partial-primitive` | a torus with start/end angles (other partial primitives work) |
| `asymmetric-chamfer` | chamfer with two distances or a distance and an angle |
| `chamfer-corner` | tests that count OCCT's chamfer corner faces |
| `offset-arc` | `Kind.ARC` walls with openings that need rounded corners |
| `shell` | shell or offset of several solids at once |
| `shell-extraction` | one shell out of a body with several |
| `closed-sheet` | a closed shell or the only face of a closed body as a sheet |
| `sheet-cut-on-boundary`, `mixed-dimension-boolean` | sheet booleans that keep boundary faces; booleans mixing solids with faces or edges |
| `unclean-boolean` | a boolean that keeps the faces it split (`SkipClean`) |
| `split` | split by anything but a plane |
| `section`, `ray-intersection`, `touch`, `projection`, `hlr` | sections, axis/face hits, touch tests, projection, hidden lines |
| `distance` | distances between kinds of value not yet handled |
| `inertia` | the inertia tensor of a face or an edge |
| `oriented-bounding-box` | the oriented bounding box of nothing |
| `uv-tessellation`, `to-splines`, `heal`, `convexity` | as named (`convexity`: a vertex at a face corner) |
| `occt-shape` | an OCP object reached a Shape constructor |
| `step-units`, `step-curves`, `step-import` | STEP in units other than mm; edges and wires in STEP; files the reader refuses |
| `brep`, `perspective-drawing` | OCCT's BREP format; a `Drawing` with a `focus` |
| `mesh-primitives` | `brep_from_stl` detection, tuned to OCCT's tessellation |
| `unbounded-face`, `extrusion-direction`, `surface-kind` | an infinite face; surfaces the kernel has no extrusion/revolution kind for |
| `uv-face`, `uv-write` | a face's parameter-space copy for pcurves the binding doesn't read; writing shapes into a face's parameter space |
| `surface-constraints`, `surface-from-points`, `gordon-point`, `gordon-rational`, `face-on-surface` | surface filling and fitting; Gordon surfaces from points or rational curves; a loop round a periodic surface |
| `offset-2d`, `offset-profile` | offsets of open wires and curved faces; planar profiles whose offset changes topology |
| `fillet-whole-curve` | a 2D round that takes a whole curve |
| `fillet-fading-crease` | a fillet the kernel refuses as too small for an edge whose faces meet almost tangentially somewhere along it, while the crease is clear elsewhere (OCCT rounds it, narrowing out) |
| `conical-projection`, `silhouette`, `unfold`, `occt-object` | as named |
| `seam-vertex`, `merge-faces` | a circle's seam vertex kept through a fuse; flat spline faces that `clean()` cannot merge |
| `extrude-until` | an extrusion stopped by a target it reaches round (walls from the target's outline needed) |
| `project` | projecting a face onto a shape |
| `stroke-fuse` | single line text whose stroke outlines the kernel's planar fuse fails on (round ends on one circle) |

Add new ids freely; keep them short and lower-case with hyphens.

### Kernel failures in boolean messages

A boolean the kernel refuses raises `ValueError` (a split, the kernel's
error itself) whose message ends with the kernel's own account of it, from
the attributes of the `KernelError` (`shape_core._kernel_failure`): the
failure kind, the kernel
routine and its code, and the remedy, e.g. `[failure NotOneFoot; in
intersect::point_class::...::compute_point_parameters (code 6); no remedy
named]`. The kernel error stays the `__cause__`. Gap ids used by tests of
OCCT defects: `fillet-size` (a fillet the kernel builds only smaller),
`tangent-chain-fillet` (a fillet that does not run on along tangent edges),
`offset-curve` (an offset curve kept as such).

### Types read from splines, and gaps found by the examples

The kernel stores some exact curves and surfaces as splines: a moved or
mirrored circle, ellipse or cylinder becomes a rational spline, and
intersection curves are polynomial. `kernel.curve_type` and
`kernel.surface_type` read such a spline as the analytic type when it is
one within `GEOM_TYPE_TOLERANCE`: a rational spline or an intersection
curve as an ellipse (a conic fitted in its plane, the larger radius
first), a spline or swept face as a cylinder (an axis from its normals, a
circle across it). Polynomial splines are not read as ellipses: a cubic
Bezier can lie within the tolerance of an elliptical arc and is meant as
a spline. Where a type still differs from upstream the gap is named in the
scoreboard's `accepted.toml`:

| id | what |
|---|---|
| `bezier-type` | the kernel keeps no Bezier kind: a Bezier edge reads `BSPLINE` |
| `intersection-conic` | a plane and cylinder meet in a polynomial spline, read as `BSPLINE` (or as a circle when the arc is short and flat enough) where upstream has an ellipse |
| `fillet-tight-arc` | a fillet along a corner arc of smaller radius than the fillet, which the kernel's blend refuses |
| `sweep-fold` | a sweep whose section reaches past the radius of the path's tightest bend: the wall on the inside of the bend runs backwards and folds through itself. OCCT builds it without noticing; the kernel's check of its body refuses it |
| `draft` | a draft whose faces the kernel cannot offset (its own `KernelGapError`, passed on) |

### Gaps and workarounds found by the documentation scripts

| id | what |
|---|---|
| `blend-corner` | a chamfer of edges meeting at an angle whose corner the kernel's blend cannot build (`corner_edges_not_computed`); OCCT builds it |
| `occt-adaptor` | `Edge.geom_adaptor()`, an OpenCASCADE curve adaptor, which the tutorials' picture scripts use to read a drawn edge's poles |

Where the kernel refuses and the port can do the job itself:

- A 2D chamfer whose cuts at both ends of a line take all of it: the kernel
  refuses it (`the chamfer takes a whole curve`); for a loop of lines the
  port cuts the corners itself (`_sheets.straight_chamfer`).
- Sewing: the kernel can close a gap a little wider than the tolerance it is
  given (faces 1e-5 apart at 1e-6). `Shell(faces)` checks every corner of
  the faces against the sewn result and refuses a gap wider than its
  tolerance, as upstream does.
- Hidden lines: a piece too short for the kernel to measure or classify
  (a few microns) is dropped; a piece of a hidden line that falls on a
  visible line (marked uncertain) is drawn hidden, joined to the rest of its
  line, as upstream draws it.

### Kernel faults named as gaps

A boolean whose kernel error is the kernel's own fault rather than a
refusal of its input (`error_class` `defect`, or the failure kinds
`NotOneFoot` and `Status`; `shape_core._kernel_fault`), or a result that
fails the kernel's own validity check (`NotSolidBecause`) made from operands
that pass it (`shape_core._invalid_result_of_valid`), raises
`kernel.gap("boolean", ...)` with the kernel's account of the failure, and
`extrude(until=...)` raises `gap("extrude-until", ...)` for such a failure
in its boolean with the target. Other boolean failures stay `ValueError`,
as above. `Solid.fillet` asks the kernel for `turn="mitre_first"`: rounds
that meet at a sharp edge they do not round are mitred where the mitre
builds, and otherwise turned round the edge (the rim of a D-shaped hole),
as OCCT builds them. It raises `gap("blend-corner", ...)` when the
kernel still cannot join a corner (`corner_edges_not_computed`), and
`gap("fillet-size", ...)` when the kernel refuses a round along edges that
close into smooth loops although the radius fits every face beside them
(within each face's curvature radius and its width, twice its area over
its perimeter; `three_d._round_fits_smooth_loops`). A radius too large for
the faces stays a `ValueError`.

### Strict mode

`build123d/strict.py` is an opt-in check on results, off by default
(`build123d.set_strict(True)`, `strict.strict_mode()` for a block, or
`BUILD123D_STRICT=1` at import). It does not change which exception a
refused operation raises (the upstream types above stay); it catches the
results that come back without an exception but are wrong:

- `UnexpectedEmptyError` (also an `EmptyResultError`): an empty result from
  inputs that show it cannot be empty. A fuse of anything is never empty. A
  cut is wrong to be empty when a vertex of an argument lies clear of every
  tool (outside its box, or `classify_point` outside its solids). An
  intersection is wrong to be empty when a vertex of one side is strictly
  inside a solid of the other. A split may be empty.
- `InvalidResultError` (also a `KernelDefectError`): a body of the result
  fails `Body.check("geometry")`, the check `Shape.is_valid` runs; `detail`
  holds the kernel's report.

Both are `StrictModeError(KernelError)` with `operation` naming the
operation and `remedy == "report"`. The check is the decorator
`strict.checked(name, empty_ok=...)` on `_bool_op` (`strict.boolean`), the
solid and face operations of `three_d.py` and `two_d.py`, `clean` and
`split`, and `Builder._add_to_context` (`strict.builder_step`, named
`"BuildPart (Mode.ADD)"` and so on). Only the outermost checked call checks
(a thread-local depth), so a builder step checks its result once, not each
boolean inside it. A kernel body found valid is remembered by `kernel_id`
(the last 256), so moved copies and a builder step's re-check of the
operation it wraps are free. When off, the cost is one global read per call.

## 8. Test markers

The markers are registered in `pyproject.toml` and handled by
`tests/port_triage.py`; see `port/README.md`. On solidcore, `kernel_gap` and
`occt_only` tests run as non-strict xfail.

```python
@pytest.mark.kernel_gap("loft", reason="lofting is not ported yet")
def test_loft(self): ...

@pytest.mark.occt_only(reason="checks the TopoDS type of wrapped")
def test_wrapped_type(self): ...

@pytest.mark.differs_valid(reason="the kernel merges the coplanar faces: 6 not 10")
def test_fuse_faces(self): ...   # the assertion was changed and must pass
```

- `kernel_gap(id, reason=...)`: use the gap id the code raises (table above),
  so the report groups tests by the capability they wait for.
- `occt_only(reason=...)`: the test inspects OCP objects (`TopoDS_*`,
  `gp_*`, BREP files) or patches OCP classes. It will never pass here.
- `differs_valid(reason=...)`: the answer is right but different (face
  counts after the kernel merges, parameterisation of a curve); change the
  assertion to accept it and say why.
- A test module that imports OCP at the top still collects while OCP is
  installed. Mark the tests that use those names.
- Mark a class (`@pytest.mark.kernel_gap(...)` on the class) only when every
  test in it needs the same capability.

## 9. Writing ported code

- Call the binding through `kernel` or `sc` (`from ._kernel import sc`);
  never import OCP in a ported module, and never hold an OCP object and a
  kernel value in the same code path.
- Take values out of shapes with `shape.wrapped`; turn a value into a
  shape with `Shape.cast(value)` or the class constructor.
- Bodies for an operation: `kernel.bodies(value, "operation name")` gives
  the bodies of any 3D or 2D value (views become sheets).
- Operations that take faces of a body (shell, offset_faces, draft) take
  views of *that* body object: check `view.body is body` and pass views (or
  `view.index` where the binding asks for record indices).
- Placement: give primitives `placement=_matrix_of(plane.location)` rather
  than moving them afterwards.
- Mass properties: `shape_core._mass_properties(value)` returns `volume`
  (the measure of the value's dimension), `center` and (for solids) the
  inertia `tensor`.
- Evaluation of 1D and 2D values: `_evaluate` (positions by fraction of
  length or by length, tangents, ends, face points and normals).
- Raise `kernel.gap(id, what)` for what the kernel cannot do, at the start
  of the method, before any partial work.

## 10. Edges and wires

Conventions the 1D layer (`one_d.py`, `constrained_lines.py`,
`objects_curve.py`) relies on, beyond the sections above.

- Free curves and binding `Wire`s carry no placement in the kernel
  (section 3); the shape holding one records the location it was moved
  to, so `Plane.YZ * Polyline(...)` reports Plane.YZ's location, and
  `offset_2d` takes its plane's normal from it as upstream does. Vertices
  taken from such a wire do not carry it: tests that read their location
  are marked `kernel_gap("curve-placement")`. Where an operation needs a
  plane normal for a straight curve with no location to give it, the
  normal is the canonical one that leans most towards +Z, then -Y, then +X.
- Free curves share no vertex values: the end of one edge and the start of
  the next are equal points but distinct `Point`s (section 4). Tests that
  count shared vertices are marked `kernel_gap("shared-vertices")`.
- A wire built from curves keeps the direction of the first curve given,
  as upstream's wire builder does.
- `Wire.clean()` merges neighbouring edges on one line or circle.
  `Mixin1D.__add__` cleans its result, and a fuse whose pieces join into
  one wire or one edge returns that.
- Booleans: `shape_core._kernel_boolean` sends edge/wire against edge/wire
  to `one_d._curve_boolean`, and edge/wire cut by, or intersected with,
  solids to `one_d._curve_solid_boolean`, which splits the curves where
  `Body.classify_point` changes along them.
- Trimming at a point on the seam of a closed edge: the point is 0.0 as a
  start and 1.0 as an end.
- Lengths and positions by length are refined beyond the kernel's own
  (`_evaluate.edge_parameter_at_length` takes Newton steps on trimmed
  lengths); circles are rational splines on [0, 1] whose parameter is not
  proportional to length.
- `kernel.moved` rebuilds an ellipse for rigid matrices
  (`_kernel._moved_ellipse`), since the binding's `Curve.moved` mixes the
  units of an ellipse's knots and interval.
- `FrameMethod.CORRECTED` on a wire is worked out edge by edge, as
  documented; `CONTINUOUS` carries it across the wire.
- Tangent constructions take an `Axis` as an endless line and solve for
  points, lines and circles analytically; other curve types raise
  `kernel_gap("tangent-constructions")`.

### Wires from loose edges

- `Wire.combine` takes the kernel's chains (`sc.Wire.chains`) and finishes a
  wire where an edge added after the first brings it back to its start, so
  a loop with a branch running on from its closing vertex comes out as the
  closed loop and a wire of the rest, as OCCT's edge connector does
  (`one_d._closed_loops`). A closed first edge does not finish the wire.
- A branching wire (`Chain`) is made only of edges that form one connected
  network; edges that do not reach the branch are fused as separate edges
  (`one_d._branches`).
- `clean()` joins neighbouring spline edges that run on without a turn
  (tangents within 1e-12 rad, OCCT's angular precision) into one spline
  (`one_d._smooth_join`, the one rule for every smooth join).
- A position or tangent asked beyond the ends of a single circular edge
  carries on round its circle (`_evaluate._round_circle`): text laid on an
  arc that is shorter than the text runs past the arc's ends on the circle,
  as OCCT's circle parameterisation does.
- A builder's `vertices()` joins the free vertices that coincide: edges added
  to a builder are fused upstream, which joins the ends that meet, while free
  curves keep their own ends (`build_common._joined_vertices`).
- Pieces of a hidden-line drawing shorter than 1e-5 are left out
  (`_hidden_lines._SHORTEST`): they are where lines meet, and the kernel
  cannot read the type of a curve that short.

### Splines: interpolation, measures and joins

- `Edge.make_spline` interpolates as OCCT's `GeomAPI_Interpolate` does
  (`_interpolate.interpolate`), so a spline through the same points has the
  same poles and knots upstream has: chord-length parameters (a periodic
  curve's closing back to its start), degree 1 through two points and 2
  through three when no tangents are given, else cubic with a double knot at
  each inner point given a tangent; a missing end tangent is the derivative
  of the polynomial through the first or last four points, and tangents
  scaled unless `scale=False` as OCCT scales them. A periodic spline is the
  clamped curve that closes on itself with the same tangent at its start.
- Lengths and centres of edges are integrated span by span between the
  curve's knots, each span cut into equal parts so that there are at least
  eight in all (`shape_core._integration_pieces`): a spline joined from
  pieces that run at very different speeds is smooth only within each span,
  and is measured as exactly as its pieces.
- `Wire.combine` joins ends that lie within 1e-7 of each other, however
  small the `tol` it is given: OpenCASCADE's edge connector joins ends
  within their vertices' tolerance, so pieces built separately (rotated
  copies of an arc, arcs of a silhouette) close as they do upstream.
- Smooth spline joins: a face's loop (`_sheets.tidied_loop(...,
  splines=True)`) and a closed wire whose first and last pieces are
  splines meeting smoothly (`one_d._merged_neighbours`) join them into one
  spline, as upstream's results have them.
- A capped sweep along an open path of several curves, not all lines and
  circles, is made a curve at a time and fused
  (`three_d._sweep_piece_by_piece`): the kernel sweeps such a path as one
  joined curve and gives one wall across an arc and the spline beside it,
  upstream a wall per path curve.
- A single rational quadratic span whose middle weight is above the
  geometric mean of the end weights is a hyperbola, which is how the kernel
  stores one; `kernel.curve_type` reads it as `HYPERBOLA`
  (`_kernel._rational_hyperbola`). A parabola is a polynomial quadratic
  span, indistinguishable from a Bezier or a spline through three points,
  and reads `BSPLINE`: gap `parabola-type` in `accepted.toml`.

## 11. Files, meshes and pickles

- Meshing goes through `build123d._meshing`: `mesh_bodies` / `mesh_value`
  give per-body `BodyMesh` buffers (positions, normals, uvs, triangles and
  each triangle's face). A build123d deflection is relative, as OCCT's is:
  `relative_tolerance(body, deflection)` is `deflection` times the body's
  largest extent.
- A mesh becomes a body with `body_from_triangles` (the kernel fits planes
  and cylinders to a closed mesh; an open one is sewn from its facets) or
  `triangle_body` (one flat face per triangle, sewn; what `Mesher.read`
  returns, as OCCT's reader does).
- `Shape.clean()` merges the faces of each body that lie on one surface
  (`sc.merge_faces`); results of booleans and blends are clean already. A
  planar sheet of one face also has the edges of its loops that lie on one
  line or one circle joined (`_sheets.tidied_sheet`), as OCCT's
  UnifySameDomain joins them.
- Pickling: `persistence.serialize_shape` writes `b"b3d-kernel-value\x01"`
  and then the value, tagged by kind: `B` body (its `.smb` bytes and
  placement), `C` curve, `P` point, `G` group, `H` chain, `W` free wire,
  and `F`/`E`/`V`/`S` for a face, edge, vertex or shell view (its index and
  its body).
- STEP goes through `sc.export_step_assembly` / `sc.import_step_assembly`
  with a tree of `sc.StepNode`; colours are written as `COLOUR_RGB`.
- 2D export reads each edge's free curve (`kernel.to_free`): circles and
  ellipses by their recognised centre and axes, anything else as the exact
  NURBS of `curve.to_nurbs()`.

## 12. Faces, shells and sketches

- **Planar faces** are built by `_sheets.planar_face(outer, inners, frame)`
  on an explicit frame (`plane_frame(plane)`), so a face made on a Plane is
  parameterised by that plane, and its domain is the face's own bounds.
  `Face.make_rect` and the sketch objects go through it.
- **Booleans of sheets give faces.** The kernel returns a multi-face sheet;
  `kernel.result_values` splits it into one-face sheets, and
  `_sheets.like_first` puts planar results back on the frame of the first
  sheet operand, as an OCCT boolean keeps the surface of the face it trims.
  When the kernel finds nothing in common between a solid and a planar sheet,
  `_sheets.common_on_boundary` gives the parts of the sheet on the solid's
  faces in its plane (a section through a cylinder's end face).
- **A one-face Shell** is held by the shell view of its sheet
  (`body.shells()[0]`), since the sheet alone reads as a Face; a Shell of the
  only face of a closed body (a sphere) is that body's closed shell view.
  `kernel.lone_shell` / `kernel.lone_face` values are moved and transformed
  with their body and viewed again.
- **Sewing** (`Shell(faces)`, `+` with a Shell operand) uses `sc.sew`; a
  result with more than one shell, more than two faces on an edge, or an
  unsewn edge lying on another is refused with ValueError.
  `Face.sew_faces` groups faces by the edges they share.
- **2D split** of a face or shell by a plane is a boolean with a half-space
  box, each piece then sorted to its side of the plane.
- **Turning a sheet over** is `sc.reverse_sheet` (in `solidcore_py/src/sheets.rs`).
- **Extruded and revolved faces** follow OCCT's orientation: an extruded
  face's normal is direction x tangent, with u along the curve; a revolved
  face's normal is the turning direction x the profile tangent
  (`_sheets.extruded`, `_sheets.revolved`). Both check the normal of the
  sheet the kernel returns and turn it over when it faces the other way
  (the kernel's cylinder for an arc's wall faces away from its axis
  whichever way the arc is swept).
- **Planar offsets.** `offset()` of a planar face offsets each loop with
  the binding's `Wire.offset_2d` to the side worked out from which way the
  loop turns (`_sheets.turns_left`), not `"outside"`/`"inside"`, which fail
  when the offset on the other side collapses. `Kind.TANGENT` is treated as
  `Kind.INTERSECTION`. A zero `offset_2d` returns the face itself.
- **Projection onto a plane** is exact: the projection is affine, so lines,
  splines and rational splines map control point by control point, and a
  circle or ellipse maps to the ellipse of its projected conjugate
  semi-diameters (`_sheets.projected_curve`).

### Silhouettes, nearest points and writing on surfaces

- **Nearest point on a face.** `FaceView.closest_point` is a local Newton
  search from the middle of the face's parameter box: on a closed surface it
  can land on the far side (the antipode on a sphere) and it fails at a pole.
  `Shape.distance_to` and friends on a face use `sc.face_closest_point`
  (`solidcore_py/src/surface_curves.rs`), the body's trimmed, global nearest
  point restricted to the one face.
- **Silhouettes** (`topology/silhouette.py`) come from the kernel's contour
  tracer, `sc.face_silhouette_curves(body, face, view_dir, perspective)`,
  which works over the face's parameter box; a surface the binding cannot
  label goes in as its NURBS form. Curves the tracer returns along the
  face's own boundary, and pieces shorter than `100 * TOLERANCE`, are
  dropped. A sphere's contour is built as the exact circle.
- **Splitting a face by curves on it** is `sc.split_face_by_curves`, which
  returns the split body and one inside point per region. Faces made this
  way take part in booleans; faces made by `sc.face_on_surface` and
  thickened outwards are refused by the boolean's closed-solid check, so
  everything written onto a surface is cut out of a body this way.
- **Parameters for writing** (`topology/uv_write.py`). A `UVFrame` maps flat
  (x, y) into the surface's *analytic* parameters: angle and height on a
  cylinder, angle and slant distance on a cone, longitude and latitude on a
  sphere, the two angles on a torus, each angle from the seam at the frame's
  +x, read from the frame and sizes in the face's record
  (`uv_write._Surface`). The kernel's own parameters are not angular
  (a cylinder's u runs over `[0, 2 pi r]`, a sphere's over `[0, 1]`), so
  `Face._uv_bounds`, `position_at` and the like stay in kernel parameters
  and the frame does not use them. Any other surface is written in kernel
  parameters, its derivatives by central differences.
- **Writing a face** lays the flat shape out on the uv plane and puts each
  edge on the surface: a span along one parameter is the surface's own
  line or circle, exactly; on a plane every curve maps exactly (affine);
  anything else is interpolated in 3D through points of the surface and
  refined to 1e-7. Interpolation (`uv_write._fitted_image`) is cubic,
  piece by piece of the source curve (its derivatives jump at its knots, and
  an interpolant across them converges slowly), at chord-length parameters
  (a rational circle's own parameter changes speed between its quarters);
  the pieces are joined with full-multiplicity knots. OCCT approximates to
  a few high-degree spans instead; the kernel integrates a face's area
  less accurately (about 1e-6 relative) when its edges are of degree above
  3, so the port stays cubic at the cost of more poles. The face is cut by
  `split_face_by_curves` out of a fresh
  carrier body (`sc.make_cylinder`, `make_cone`, `make_sphere` with a
  placement that turns the seam, or a revolved circle for a torus) whose
  seam lies opposite the face, or at the target's seam for a face that goes
  once round, whose two sides are then not cut along; the regions kept are
  those whose inside point maps into the flat shape. The kernel takes
  vertices within about 1e-5 as one, and cannot cut off a strip a few times
  that thin, so sides of such a face within 5e-5 of the seam (on the
  surface) are moved onto it, and a face a few microns short of a whole
  turn comes out closed round the seam where OCCT keeps the slit. The result has the target's normal (`_sheets.reversed_sheet`
  otherwise). The face's own surface therefore has the carrier's frame, not
  the target's: tests compare parameter ranges in the target's analytic
  parameters, read back with `uv_write.surface_parameters`.
- **A face's outline in those parameters** is `uv_write.developed_outline`:
  each loop is followed with continuous parameters (seam edges land a period
  apart; where a loop passes through a pole the outline runs along the
  pole). `uv_offset` offsets curved faces on it, with `sc.offset_profile`
  as the planar offset; the geodesic offset integrates the geodesic
  equation with the analytic derivatives. A blend's torus, which the kernel
  keeps as a rational spline, is treated as the torus it recognises; a
  B-spline surface is written onto a face over its whole domain
  (`_surface_fit.spline_face`), so an offset can grow past the face. Flat
  edges shorter than 5e-5 are dropped before writing (the kernel cannot cut
  along them). Left as gaps (`offset-2d`): corners that meet round a cone
  under `Kind.INTERSECTION` (the kernel's planar offset extends an arc along
  its tangent to mitre it, OCCT along its circle), surfaces of revolution
  kept as rational splines (their parameters change speed at the knots, so
  an image across one does not converge), and geodesic offsets whose many
  bands and discs the planar boolean cannot join.
- **Surfaces through points** (`Face.make_surface_from_array_of_points`,
  `topology/_surface_fit.py`) interpolate the grid: global interpolation
  along u then v, averaged chord-length parameters and averaged knots, the
  degree the point count allows up to `max_deg`. OCCT approximates within
  1e-3 instead, so volumes and areas differ slightly (an interpolating
  surface stays nearer the sampled function). `surface-from-points` now
  refuses only `smoothing`.
- **Writing across the seam of a closed B-spline surface** (a spline profile
  revolved, which the kernel keeps as a rational spline face all the way
  round) is refused (`uv-write`): the face is cut from the surface as
  stored, whose seam is fixed, and the kernel's split fails on curves
  across it. A face that keeps off the seam is written.
- **A circle's parameter** is not taken as proportional to its length unless
  its speed is: a circle's label can sit over a rational quadratic spline
  (a section through a revolved body, a cylinder's rims), whose speed
  changes along each quarter, so `kernel.has_constant_speed` measures it.

### Where faces meet

`Shape.intersect` and `touch` between faces and shells use
`sc.face_intersections(body, face, other, other_face)` (in
`solidcore_py/src/intersections.rs`), the kernel's face/face intersection
trimmed to both faces: the curves where they cross, as NURBS, and the points
where they only touch. `topology/_contacts.py` runs it over the face pairs
whose boxes meet and adds what it leaves out: where a curved face ends on
the other face (the boundary arc of a cylinder lying on a plane), its edges
are checked against the other face. Curves against curved faces are sampled
against the face's closest point, so runs that lie on the face come back as
edges and crossings as points. Faces that overlap are found apart from
that: coplanar planar faces by `sc.boolean2d(..., "intersect")`, since the
3D sheet boolean refuses faces that share stretches of edge; curved faces on
one surface by a sheet boolean. An `Axis` or a `Plane` operand stands in as
a long edge or a large square face, sized from the other shape's box
(`_contacts.bounded`). A curve of no length the kernel gives where two
faces only touch (a plane touching a cylinder at the end of its edge) is
taken as a touching point.

### Text

Text is drawn from font outlines read with fontTools (`build123d.text`,
`topology/_glyphs.py`), following OCCT's `StdPrs_BRepFont` and
`Font_TextFormatter` so that glyphs, advances and alignment agree with
upstream:

- Glyphs are read unhinted at 4800 px per em (72 pt at 4800 dpi) in 26.6
  fixed point with FreeType's rounding, then scaled by `size / 4800`.
  Quadratic segments (with implied on-curve midpoints) and cubic segments
  become Bézier curves, straight runs lines; a closing line is added for
  outline fonts, and single-stroke fonts keep their contours open.
- Contours are turned counterclockwise and nested even-odd by containment;
  each outer contour with the holes directly inside it makes a planar face.
  One face makes a `Face`, several a compound; a single-stroke glyph is a
  compound of wires.
- Layout: advances with the `kern` table's pairs (the last character is
  kerned against itself, as OCCT does), tabs of eight spaces, line spacing
  from `hhea`, and OCCT's horizontal and vertical alignments.
- Fonts are found by `FontManager`, which keeps OCCT's font aliases (`arial`
  → Helvetica, FreeSans, DejaVu Sans, ...), names system fonts by
  FreeType family and style, and synthesizes italic by a 10 degree shear when
  a family has no italic face.
- `single_line_width` outlines strokes with `offset_2d`; a stroke too wide for
  the kernel's open-curve offset raises `gap("offset-2d")`.

### Sheet metal

`sheet_utils.py`, `operations_sheet.py` and `build_sheet.py` work on kernel
values only:

- **Development.** A plane develops by a frame fixed by the plane alone
  (origin the foot of the perpendicular from the world origin, x
  `_sheets.default_x_dir(normal)`), a cylinder by its recognised axis made
  canonical (largest component positive, origin nearest the world origin),
  with x the arc length at the developed radius and y along the axis. The
  surface's own parameterisation is not used there: the kernel's may run u
  along a cylinder's axis, and a face rebuilt by a boolean may come back on
  another frame. Unfold lays the largest flat by its surface frame, as
  upstream does, and places the rest by their shared edges; only planes and
  cylinders unfold, the rest is refused with `gap("unfold")`.
- **Rolling** a developed face back maps its loops onto the cylinder
  (circles stay exact arcs, other curves are sampled) and trims the surface
  with `sc.face_on_surface`. That face carries a loose tolerance and
  `sc.sew` takes the tolerance of the first body it sews, so the rolled face
  is given its carrier's tolerance first (`_with_tolerance_of`).
- **Sewing** keeps no record; `history.sewn_record` reads one from the
  geometry (faces by centre and area, edges by lying on one another), and
  `_in_sheet` finds an edge or face of an older sheet in the current one by
  its geometry, so a selection made before an operation still applies.
- **Booleans of shells** resew their faces into shells, and a cut also
  removes the faces lying on a cutter's boundary (`Shell._bool_op`,
  `Face._bool_op`). A shell's split pieces are shells.
- **Thickening** tries `sc.thicken` on the whole sheet, else thickens it
  face by face and fuses the slabs. The kernel merges the coplanar side
  faces of a flat and the bend beside it; `side_faces_split` imprints them
  apart again along the lines where the sheet's faces meet its rim.
- **Gaps met:** `split` (a face split by a surface), `section` (coplanar
  faces touching along an edge, two cylinders), `thicken` (a sheet whose
  walls meet once offset), `history` (what an operation did to a vertex)
  and `unfold`.

### Split pieces, merged faces and face order

- **Split pieces.** A face or sketch split by a plane with `Keep.BOTH` or
  `Keep.ALL` gives each side as its own sheet; the pieces are then sewn into
  one body and returned as its faces (`shape_core._faces_joined`), so the
  sides share the edge they were cut along, as upstream's splitter leaves
  them. A shell's pieces cannot: a kernel shell is a connected set of faces,
  so shells sharing an edge would be one shell. A compound of the shells a
  split gives counts each cut edge (and its two vertices) once per side.
- **Merged faces keep the first frame.** `Shell +` sews and cleans; the
  kernel's merge of coplanar faces keeps the surface of any one of them,
  where upstream's unify keeps the first one's. `two_d._on_first_frames`
  puts each merged planar face back on the frame of the first given face it
  covers (`_sheets.reframe`), so a sheet plus its mirror image unfolds along
  the first half's x as upstream.
- **Face order.** The kernel's sewing orders a sheet's faces its own way,
  not upstream's (which follows its sewing's walk from the first face), so
  a selection that falls back on face order for ties (`group_by` of two
  symmetric faces, say) can pick the other one.
- **T-junctions.** Where a face's vertex lies on another face's edge (a
  teardrop hem's return touching the plate), the kernel's sewing splits the
  edge there; upstream's leaves it whole.

### Smooth splines in a cleaned sketch

`clean()` of a planar face (and the tidying of a sketch boolean) joins the
splines of a loop that meet end to start with one tangent direction, within
`Precision::Angular()` (1e-12 rad), into one spline, exactly (the kernel's
`Curve.joined`, by `one_d._smooth_join` as for a wire), as OCCT's
UnifySameDomain does with `ConcatBSplines`: the quadratic Béziers of a
TrueType glyph between its corners become one B-spline each. A loop that is
smooth all round becomes one closed spline whose vertex is where its first
two curves met, as OCCT keeps it. The kernel keeps no Bézier kind, so OCCT's
test that both edges are of one kind (Bézier with Bézier, B-spline with
B-spline) is not made. A polynomial quadratic of one span (a glyph's Bézier)
is an arc of a parabola and is never read as a circle by `geom_type`.

### Shadows and offsets with corners

- A shadow loop that is all arcs of one circle (the pieces of a silhouette
  found one by one, whose radii differ within the tolerance) is cast as the
  whole circle fitted to points along all of them
  (`operations_generic._whole_circle`); a shadow loop that does not close
  is tried again with its pieces of one line or circle joined.
- `offset` of a planar face with `Kind.INTERSECTION` or `Kind.TANGENT`
  raises `gap("offset-extension")` where the offset must extend a curve
  other than a line to meet its neighbour (a convex corner growing, a
  reflex one shrinking; `_sheets.extends_a_curve`): OpenCASCADE carries an
  arc on round its circle, the kernel's offset a line tangent to it, which
  encloses a different area.

## 13. Shape history (`Select.LAST` / `Select.NEW`)

`topology/history.py` keeps what an operation did to its inputs' sub-shapes
as the kernel reports it (`sc.boolean(..., history=True)`,
`sc.blend(..., history=True)`, `sc.split_by_sheet(..., history=True)`).

- A `ShapeHistory` is a list of steps. A step maps each face, edge and
  solid of a result, by `kernel.same_key`, to the input sub-shapes it came
  from, each `kept`, `modified` or `generated`. Steps chain with `merge`;
  records of operations side by side (the pieces of a cut) are merged into
  one step. `before` and `brought` name the inputs that were there and that
  the operation brought in, as upstream.
- `ShapeHistory.from_kernel(record, operands, result, lumps)` reads a kernel
  `History`. Its indices are on the operation's result body; pass
  `kernel.lumps_with_indices(result)` (or the one-face sheets of a boolean of
  faces) to speak of the bodies that are wrapped. Relations: `face`,
  `offset_of` and `edge` are the same kind (kept or modified as the change
  says); `along_edge` is generated. Two inferences fill what the kernel
  leaves out: an edge with no origin (where two faces meet) is generated
  from the input faces of the faces it bounds, and a blend face with no
  origin is generated from the nearest blended edge.
- A solid is kept only when all its faces are kept from one operand, face
  for face; any other result solid is new, as upstream's fused solid is.
- Booleans (`Shape._bool_op`), `fillet`, `chamfer`, `split` (plane, face or
  shell) and `clean` attach records with `_made_by`. Booleans of edges and
  wires, and `clean`, are recorded from geometry (`ShapeHistory.of_curves`,
  `history.merged_faces`): the kernel keeps no record of those.
- `_made_by` stores the wrapped value the record speaks of in
  `_history_at`. A relocated copy that shares the record maps its
  sub-shapes back there by position (`Shape._recorded_keys`) before asking
  the record.
- Vertices have no history in the kernel: selecting vertices by
  `Select.LAST`/`NEW` raises `gap("history")`. A wire's edges are made anew
  each time they are read, so no record can name them either.
- The records of OpenCASCADE algorithms (`from_boolean`, `from_algorithm`,
  `from_sewing`, `from_unify`, `from_relocation`) raise `gap("history")`.

`_kernel.lumps_with_indices(body)` gives a body's lumps with, for each, the
record indices in `body` of its faces and edges (the numbering
`_record_of_shells` uses), which is what a history indexed on `body` needs.

