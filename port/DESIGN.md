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
| `Wire` | `kernel.Chain`: a tuple of edges (`sc.Edge` views or `sc.Curve`s) |
| `Edge` | `sc.Edge` view of a body, or a free `sc.Curve` |
| `Vertex` | `sc.Vertex` view of a body, or a `kernel.Point` |
| `Compound` (`Part`, `Sketch`, `Curve`) | `kernel.Group`: a tuple of values and a placement |
| an empty shape of any class | an empty `Group` (`kernel.empty()`) |

`kernel.kind_of(value)` gives the class name for a value, and
`Shape.cast(value)` builds the shape class for it. A one-face sheet body casts
to `Face`. A body whose solid count is more than one is never wrapped: every
kernel result goes through `kernel.lumps()` (see 6), and several lumps become
a `Part` (a `Group` of solids).

**Empty shapes.** The binding cannot make an empty `Body` (a record with no
shells is refused), so emptiness lives on the Python side: an empty shape
wraps an empty `Group`, which is falsy, has no sub-shapes, and pickles as
`Group((), None)`. Setting `shape.wrapped = None` stores the empty `Group`.
`Shape.is_empty` is `kernel.is_empty(shape.wrapped)`. Test `shape.is_empty`,
never `wrapped is None`.

**Views** (`sc.Face`, `sc.Edge`, `sc.Vertex`, `sc.Shell`) are what `faces()`,
`edges()`, `vertices()` and `shells()` return. A view is a body plus an index:
cheap, evaluated in the body's placed coordinates, and it knows its
neighbours (`edge.faces()`, `face.loops()`, `vertex.edges()`). Fillet and
chamfer take edge views of the body they act on, and shell takes face views.

**Free values** stand alone: `Body`, `Curve`, `Point`, `Chain`, `Group`. A
`Curve` or a `Point` has no placement; moving one transforms it.

**Wire = Chain.** The binding has no wire body, so a wire is a `Chain` of
edges in order. A face's loops come out as Chains (outer loop first). Edge
direction inside a chain is not stored: `_evaluate.segments(chain)` orients
each edge by how it connects to its neighbours. `Wire(edges)` makes a Chain;
a Chain inside a Chain is flattened.

## 2. How views become standalone shapes

`kernel.to_free(value)` takes a view out of its body:

| View | Becomes |
|---|---|
| `sc.Face` | `face.to_sheet()`, a one-face sheet body (`KernelGapError` for a closed single-face body such as a sphere) |
| `sc.Edge` | `edge.to_curve()` |
| `sc.Vertex` | `kernel.Point` |
| `sc.Shell` | the body when it has one shell, else the lump holding the shell (`gap("shell-extraction")` if none) |
| `Chain` | a Chain of the free forms of its edges |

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
- `Curve`, `Point`, `Chain`: none (identity); moving transforms the geometry.

`kernel.moved(value, M)` composes, `kernel.located(value, M)` replaces (it is
`moved(inverse(current) @ M)`), and `Shape.move/moved/locate/located` and
`location` go through them. Matrices are 4x4 nested lists;
`shape_core._matrix_of(location)` and `_location_of(matrix)` convert to and
from `Location`.

Transforms that are not rigid (scale, mirror, `transform_geometry`,
`transform_shape`) use `kernel.transformed(value, M)`: the body is moved by
`M` and then resolved (`body.moved(M).resolve()`), so the result carries the
new geometry and no placement.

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

## 6. Kernel results

Every body the kernel returns is split with `kernel.lumps(body)` (a solid
per lump, voids kept with their lump) before it is wrapped. One lump becomes
a `Solid`, several a `Part` (`three_d._make_3d_result`). Booleans
(`Shape._bool_op(args, tools, "fuse" | "cut" | "intersect")`):

- fuse: everything fused together;
- cut: each argument minus all tools;
- intersect: the fusion of the arguments common with the fusion of the tools.

The kernel merges coplanar faces itself, so `clean()` is a no-op and fuse's
`glue` and `tol` are ignored.

## 7. Errors

| Situation | Raised |
|---|---|
| the kernel or this port cannot do it yet | `KernelGapError`, made with `kernel.gap(gap_id, what)`; `error.operation == gap_id` |
| fillet/chamfer refused (`KernelRefusalError`, `KernelError`) | `ValueError` as upstream, chained `from` the kernel error |
| shell/offset refused | `RuntimeError` as upstream, chained |
| a method not yet ported meets a kernel value | `KernelGapError` via `kernel.guard_unported` |

`KernelGapError` always propagates: never catch it to fall back to something
else. The default is upstream behaviour (the exception type upstream raises,
with the kernel error as `__cause__`); a strict mode that surfaces the kernel
errors directly can be added later without changing call sites.

Unported code: the classes `Mixin1D`, `Edge`, `Wire`, `Mixin2D`, `Face` and
`Shell` still contain OCP methods. `kernel.guard_unported(cls, gap_id,
ported={...})` wraps every method of the class that is not in `ported` so
that the TypeError/AttributeError an OCP call raises on a kernel value, or a
TopoDS result reaching `Shape.__init__` (`gap("occt-shape")`), becomes
`KernelGapError(gap_id)` (`"curves"` for 1D, `"faces"` for 2D). When you port
a method, add its name to the `ported` set at the bottom of the module.

### Gap ids in use

| id | what |
|---|---|
| `curves` | making or editing curves, wires; unported Edge/Wire methods |
| `faces` | making faces (from wires, planes, surfaces); unported Face/Shell methods |
| `sew` | sewing faces into a shell |
| `extrude`, `revolve`, `loft`, `sweep`, `thicken`, `draft` | the solid builders |
| `text` | text |
| `history` | `Select.LAST` / `Select.NEW` and shape history |
| `partial-primitive` | primitives with partial angles (wedge-shaped cylinder, sphere segment, ...) |
| `asymmetric-chamfer` | chamfer with two distances or a distance and an angle |
| `offset`, `offset-arc` | offset of a closed solid; `Kind.ARC` walls that need rounded corners |
| `shell-extraction` | one shell out of a body with several |
| `split` | split by anything but a plane |
| `section`, `ray-intersection`, `touch` | sections, axis/face hits, touch tests |
| `oriented-bounding-box`, `uv-tessellation`, `to-splines`, `heal`, `convexity` | as named |
| `occt-shape` | an OCP object reached a Shape constructor |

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
- Placement: give primitives `placement=_matrix_of(plane.location)` rather
  than moving them afterwards.
- Mass properties: `shape_core._mass_properties(value)` returns `volume`
  (the measure of the value's dimension), `center` and (for solids) the
  inertia `tensor`.
- Evaluation of 1D and 2D values: `_evaluate` (positions by fraction of
  length or by length, tangents, ends, face points and normals).
- Raise `kernel.gap(id, what)` for what the kernel cannot do, at the start
  of the method, before any partial work.
