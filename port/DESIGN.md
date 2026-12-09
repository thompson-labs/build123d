# Topology on solidcore: design

How build123d's topology classes sit on the `solidcore_py` binding. This is
the contract for code that ports the rest of build123d (curves, sketches,
extrude/revolve/loft/sweep, import and export): read it with
`solidcore_py/python/solidcore_py/_core.pyi`.

Everything kernel-facing goes through `src/build123d/topology/_kernel.py`
(imported as `kernel`). Evaluation of edges, wires and faces is in
`_evaluate.py`. `_occt.py` holds the OCP helpers that modules not yet ported
still call; ported code never imports it.

## 1. What `.wrapped` holds

`Shape.wrapped` holds one *kernel value*. The kinds of value, and which
build123d class wraps which:

| Class | `.wrapped` |
|---|---|
| `Solid` | `sc.Body` of kind `"solid"` with one lump (one outer shell, any voids) |
| `Shell` | `sc.Shell` view of a body, or a `"sheet"` `Body` |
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
  geometry. A Chain of views is taken out of its body first.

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
`hash(kernel.same_key(wrapped))`, consistent with it. `copy.copy(shape)`
keeps the same value (the copy is equal); `copy.deepcopy(shape)` gives a new
value with new identity (`shape_core._distinct_copy`). Pickling keeps the
value (bodies pickle with their pending placement).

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
(an extrusion of collinear edges) with the kernel's `merge_faces`, solids
only (see section 10 for its record). Known differences from OCCT that tests meet:

- the order of sub-shapes (a box's vertices, edges and faces come out in
  another order; `filter_by` keeps it);
- chamfer corners: where three chamfered edges meet the kernel makes one
  corner face, OCCT several (a 1x2x3 box chamfered 0.2: 18 faces, OCCT 26);
- a sheet cut leaves faces lying on the tool's boundary, OCCT removes them;
- fillet and chamfer skip seams and edges where the faces meet tangentially
  (OCCT blends nothing there either).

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
| `extrude-until` | an extrusion stopped by a target it reaches round (walls from the target's outline needed) |
| `project` | projecting a face onto a shape |

Add new ids freely; keep them short and lower-case with hyphens.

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

## 10. Shape history (`Select.LAST` / `Select.NEW`)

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

