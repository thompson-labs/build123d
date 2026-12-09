# KERNEL_MAP: build123d on solidcore

What each OCCT-touching function of build123d needs from a kernel, and which solidcore operation provides it,
or exactly what is missing. Porting work starts from this map.

- **build123d:** tag `v0.14.0`, package `src/build123d`.
- **solidcore:** commit `a9c4f93`. Applications call `solidcore-ops` (operations), `solidcore-tess` (meshes),
  `solidcore-record` (geometry as data, STEP model) and `solidcore-step` (STEP read/write); the kernel facade
  `solidcore` is named only where ops lacks something the kernel has.

## How to read this

**Paths.** An unqualified path is in `solidcore_ops` (`curve::offset_planar` is `solidcore_ops::curve::offset_planar`);
`Body::x` is the method `solidcore_ops::Body::x`; "record" is `solidcore_record::brep` (`Brep`, `Curve`, `Surface`);
`solidcore::…` is the kernel facade; `solidcore_tess`, `solidcore_step` are those crates. Ops calls name faces,
edges and vertices by record index through an `Order` (from `Body::from_record` / `Body::to_record`) and change
the body they are given: copy first (`Body::copy`).

**Verdicts.**

| Verdict | Meaning |
|---|---|
| `have` | An ops (or tess/record/step) call does it; signature and doc read at the pinned commit |
| `have-partial` | Ops covers the common case; the column "Missing / note" says what is not covered |
| `kernel-has-not-ops` | The kernel facade has it; no ops entry (and, where noted, no record form) |
| `missing` | Neither ops nor the kernel has it; the closest pieces are named |
| `occt-only` | An OCCT concept with no meaning outside OCCT (its file format, its VTK bridge) |
| `pure-python` | Needs no kernel: value maths, data, handles, or non-OCCT libraries |

**Survey rule.** A Python AST pass over `src/build123d` (1,838 functions and methods; nested functions fold into
the one that defines them) marks a function as kernel-touching when it names an object imported from `OCP` (or the
OCCT-bound `ocpsvg`, `ocp_gordon`, `vtkmodules`), calls a CamelCase method (`.Value()`, `.Perform()`, also
`D0`-`D3`/`DN`), or reads `.wrapped`. **640 functions in 32 files** match: 464 name OCP objects, 404 read
`.wrapped`, 34 only call CamelCase methods. 23 of the 640 are false positives of the CamelCase rule (lib3mf,
ElementTree, file objects); they are kept, as capability X14, so the index is complete. Counts below are of
functions that touch OCCT directly: a public method that reaches OCCT only through another build123d function
is not counted again, so "Fns" undercounts reach. Where reach matters (the gap ranking) the public API behind a
gap is named.

**What was not done.** Nothing was built or run: verdicts come from signatures and doc comments, not
measurements. Whether a construction keeps analytic surfaces, and how fast it is, has to be measured.

## Answers to the open questions

| Question | Answer | IDs |
|---|---|---|
| Wires as bodies | The record schema has wire shells (`Shell::Wire`) and the kernel has `topology::brep::p3::make_wire_edge`, but `solidcore-convert` refuses wire and vertex shells (`Unsupported::NotYet`) and ops has no builder. Free edges and wires must live in the binding as chains of record `Curve`s with intervals; every curve query (Q1-Q10) takes record curves, so this works for everything except passing a wire as a body (booleans, `section` of wires) | W1, M2 |
| Face of a solid as a sheet | No single op. `trim::remove_faces` (drop every other face) or a record holding just that face through `Body::from_record` | F10, M19 |
| Edge as a trimmed curve | Yes as data: a record edge is a `Curve` plus an interval; `Body::edge_curve`, `curve_fit::edge_as_curve` (refuses rational edges), `curve::closest_point_over`, `curve::offset_on_surface_over` all take an interval | C8 |
| Tangent constructions | Missing. Only plain-number pieces: `sketch_arc::{tangent_arc_centre, three_point_circle, bisector_centre}`, `measure::tangent_contact_*` | W4, C2 |
| Text | Missing, and not a kernel job: glyph outlines (fontTools) to Bezier `Curve`s, then `sweep::planar_faces` | X13 |
| Analytic surfaces through extrude/revolve/blend | The record keeps planes, cylinders, cones, spheres, tori, placed revolutions, blends by definition and screw sweeps (`Surface::{Plane, Cylinder, Cone, Sphere, Torus, PlacedRevolution, Blend, Sweep}`). `sweep::from_seg2` documents that lines and arcs stay analytic, `sweep::extrude` takes a profile's arcs as given, and exact rounds read back as a torus (`face_surface::Exact::Torus`). There is no extrusion-surface kind: an extruded spline becomes `Surface::Spline`. Recognition: no ops query; the kernel has `BSplineSurface::recognised_analytic` (plane, cone, sphere, revolution, extrusion) and `solidcore_convert::recognised`; ops can compare (`face_surface::{same_surface, same_revolution}`). Not measured here | S2, P2, P3, M5 |
| 2D offset and corner fillet | Offset: `curve::offset_planar` for one curve (rounded corners); the kernel's `primitive::api_primitives::create_offset_profile` does closed profiles with round or extended corners, not in ops. Corner fillet/chamfer of curves: missing | W2, W3 |
| Projection of curves onto faces | Parallel (`sweep::project_curves`, per face) and square to the surface (`sweep::drop_curves`); onto a plane exactly (`spline_projection::project_curve`). Conical projection from a point is missing | M11, M12 |
| Sections and slices | Body by plane as closed regions (`prism::plane_section_regions`), face by plane (`sweep::face_section`), two surfaces (`surface_intersection::intersect`), curve by plane (`curve::plane_section`). Body by body or sheet by plane returning edges: missing (workaround `boolean::imprint_edges`) | M4, Q5 |
| Split by plane or face | `split::{split_body, split_body_by_sheet, split_faces}`, `trim::{split_sheet, trim_sheet, split_face_by_curves}` | M3, M13 |
| Mirror and non-uniform scale | `Body::transform` takes any affine map: reflections mirror, a non-uniform scale or shear turns the geometry into NURBS; maps from `affine::{reflection, scaling, …}`; `curve::transform` for curves | T1 |
| Loft options | `sweep::loft` (degree 1 = ruled), `loft_to_point` (vertex end, planar section), `loft_rails` (guide rails), `loft_leaving`/`loft_with_ends` (end conditions). Missing: a vertex at both ends | P4 |
| Sweep options | `sweep::sweep_placed`/`curve_sweep` with `SweepFrame::{Follow (rotation-minimising), Translate, Upright(dir)}`; `sweep::sweep_controlled` (`Orientation::{Perpendicular, Parallel, Direction}`, twist, end scale, up to two rails); multi-section along a path: `loft_centerline`, `sweep_stations`. Missing: a Frenet law, auxiliary-spine mode, transition modes at sharp path corners | P5, P6 |
| Thicken, draft | `offset::{thicken, thicken_closed}`, `offset::draft` | M9, M10 |
| Helix | Kernel only: `solidcore::primitive::api_curves::create_helix` (tapered radius, turns, handedness, tolerance; a cubic B-spline). In ops a helix exists only inside sweeps | C7 |
| Bezier | Record `Curve::Spline`/`RationalSpline` built directly, or `curve::cv_curve` | C4 |
| Interpolated / approximated splines | `curve_fit::ep_curve*` (end tangents, chord-length parameters); no per-point tangents, given parameters or periodic interpolation. Approximation of a point list within a tolerance: only via `ep_curve` + `curve_fit::rebuild_within` | C5, C6 |
| Gordon | `network::gordon` (certified bound returned) | F7 |
| Distance between shapes | `contact::boundary_distance` (certified bracket), closest points `Body::{closest_faces, closest_to_point, closest_to_curve, closest_to_segment}`; free curve to free curve missing | Q23 |
| Point in solid | `Body::{classify_point, classify_points}` | Q24 |
| Mass properties incl. inertia | `Body::mass_properties` (`MassPropertiesEstimate`: volume, area, centroid, moments, products, tensor); principal axes are an eigen solve on the tensor. Curve centroid missing | Q20, Q9 |
| Hidden-line removal | `hlr::{prepare, hidden_lines}` and `hlr::silhouettes`, orthographic only | X11, X12 |
| Meshing (STL/3MF/glTF) | `solidcore_tess::{plan, mesh}` give triangles, normals and face (u, v); the file writers are Python | X5, X6 |
| STEP with names, colours, assemblies | Write: `solidcore_step::write::product::{products, bodies, solidcore_bodies}`; read: `solidcore_record::step::product::read`, `solidcore_step::topology::read_solids`, `step_assembly::placed_bodies` | X1, X2 |
| Healing / fix | `heal::{heal_tolerance_defects, repair_bad_gaps, heal_curve_cusps, heal_periodic_seams}`; no catch-all | M15 |
| Per-operation history | `history::{recorded, recorded_into}` (faces and edges of one operand: kept/split/merged, offset-of, made-along-edge) and `provenance::{attach, carried}` (any operation, two-operand booleans included). No vertex history; "generated" relations only for offsets and some sweeps | H1 |

## Summary

| Verdict | Capabilities | build123d functions |
|---|---:|---:|
| have | 56 | 206 |
| have-partial | 33 | 168 |
| kernel-has-not-ops | 2 | 3 |
| missing | 5 | 37 |
| occt-only | 2 | 4 |
| pure-python | 5 | 222 |
| **total** | **103** | **640** |

| Group | Capabilities | Functions | have | have-partial | kernel-has-not-ops | missing | occt-only | pure-python |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| values | 5 | 234 | 1 | 1 |  |  |  | 3 |
| curves | 10 | 26 | 3 | 5 | 2 |  |  |  |
| curve queries | 10 | 26 | 8 | 2 |  |  |  |  |
| wires | 6 | 38 | 1 | 3 |  | 2 |  |  |
| faces | 10 | 42 | 6 | 3 |  | 1 |  |  |
| face queries | 8 | 40 | 7 | 1 |  |  |  |  |
| solids | 8 | 30 | 4 | 4 |  |  |  |  |
| modelling | 20 | 66 | 12 | 8 |  |  |  |  |
| measure | 11 | 36 | 8 | 2 |  | 1 |  |  |
| exchange | 14 | 74 | 6 | 3 |  | 1 | 2 | 2 |
| history | 1 | 28 |  | 1 |  |  |  |  |

## Capability table

Fns: build123d functions that touch OCCT for this capability (direct). OCCT classes: the most used, from those functions.

### Values

| ID | Capability | Fns | OCCT classes | solidcore | Verdict | Missing / note |
|---|---|---:|---|---|---|---|
| V1 | Vector / Axis / Plane / Location / Matrix maths (gp_* value types) | 103 | `gp_Trsf`, `TopLoc_Location`, `gp_Vec`, `gp_Ax3`, `gp_GTrsf`, `gp_Dir`, `gp_Pnt`, `gp_Quaternion` | numpy; `ops::affine` has the same maps if kernel parity is wanted (`translation`, `rotation`, `scaling`, `reflection`, `then`, `inverse`) | pure-python | No kernel object involved; gp_Trsf/gp_Ax3/gp_Quaternion become 4x4 arrays. |
| V2 | Colour (Quantity_Color) | 4 | `Quantity_Color`, `Quantity_TypeOfColor`, `Quantity_ColorRGBA` | - | pure-python | Named-colour table and sRGB conversion are plain data. |
| V3 | Shape handle plumbing (`.wrapped`, null/same/equal/hash, cast, compound children, pickling state, kernel lists, exceptions) | 91 | `TopoDS_Shape`, `TopoDS_Compound`, `TopoDS_Edge`, `TopoDS_Iterator`, `TopAbs_ShapeEnum`, `TopoDS_Wire`, `TopLoc_Location`, `TopoDS_Shell` | binding object = `ops::Body` + `ops::Order` + record index; `ops::Error` replaces Standard_Failure | pure-python | OCCT TShape identity (IsSame/IsPartner) becomes (body, record index); identity across operations comes from history (H1). |
| V4 | Placement without copying geometry (TopLoc_Location: located, moved, relocation) | 11 | `TopLoc_Location`, `TopoDS_Shape` | `ops::Body::transform` (moves geometry in place on a copy); placements of assembly instances are plain data in `solidcore_record::step::product` / `ops::step_assembly::placed_bodies` | have-partial | No shared-geometry instancing: a body has no location of its own, so `moved()` costs a copy+transform; keep the location in the binding and apply it lazily. |
| V5 | Topology exploration (sub-shapes, ancestors, adjacency, wire order, connected edges/faces, seams, top-level shapes) | 25 | `TopoDS`, `TopExp_Explorer`, `TopoDS_Shape`, `BRep_Tool`, `TopoDS_Face`, `TopoDS_Edge`, `TopoDS_Compound`, `TopAbs_ShapeEnum` | `ops::Body::to_record` -> `solidcore_record::brep::Brep` (regions, shells, faces, loops/uses, edges, vertices) with `ops::Order`; `stitch::open_edges` | have | Pure traversal of the record in the binding. |

### Curves

| ID | Capability | Fns | OCCT classes | solidcore | Verdict | Missing / note |
|---|---|---:|---|---|---|---|
| C1 | Line, polyline, circle, arc (centre, 3-point), ellipse | 6 | `BRepBuilderAPI_MakeEdge`, `gp_Elips`, `GC_MakeArcOfCircle`, `gp_Ax2`, `Geom_Line`, `TopoDS_Edge`, `gp_Circ`, `GC_MakeArcOfEllipse` | record `Curve::{Line, Polyline, Circle, Ellipse}` + interval; `curve::{circle, arc_about, arc_through, circle_through}` | have | - |
| C2 | Tangent arc (arc from a point and start tangent to an end point) | 1 | `BRepBuilderAPI_MakeEdge`, `GC_MakeArcOfCircle` | `sketch_arc::tangent_arc_centre` (2D, plain numbers) then `curve::arc_about` | have-partial | 3D tangent-arc constructor missing; the binding must work in the arc's plane (plain maths in `solidcore-geom`). |
| C3 | Parabola, hyperbola arcs | 2 | `BRepBuilderAPI_MakeEdge`, `GC_MakeArcOfParabola`, `gp_Parab`, `GC_MakeArcOfHyperbola`, `gp_Ax1`, `gp_Hypr` | kernel curve kinds `CurveKind::{Parabola, Hyperbola}`, conic arcs in `solidcore::nurbs::crv_basic` (`conic_data`, rational quadratic) | kernel-has-not-ops | Record has no parabola/hyperbola kind; ops has no constructor. Needs an ops call returning the exact rational quadratic `Curve::RationalSpline`. |
| C4 | Bezier and B-spline from poles, knots, weights | 5 | `BRepBuilderAPI_MakeEdge`, `Array1_double`, `Array1_gp_Pnt`, `Geom2d_Circle`, `Geom2d_Curve`, `Geom2d_Ellipse`, `gp_Dir2d`, `gp_Pnt2d` | record `Curve::{Spline, RationalSpline}` built directly; `curve::cv_curve` (clamped, uniform knots); `spline::spline` | have | - |
| C5 | Interpolated spline through points (tangents, periodic, parameters) | 1 | `Array1_gp_Vec`, `BRepBuilderAPI_MakeEdge`, `GeomAPI_Interpolate`, `HArray1_bool`, `HArray1_double`, `HArray1_gp_Pnt` | `curve_fit::{ep_curve, ep_curve_with_ends, ep_curve_with_end_conditions}` | have-partial | Only end tangents and chord-length parameters. Missing: a tangent at every point, caller-given parameters, periodic interpolation (`closed_cv_curve` is a periodic control polygon, not interpolation), tangent scaling. |
| C6 | Spline approximating points (tolerance, degree range, smoothing) | 1 | `BRepBuilderAPI_MakeEdge`, `GeomAPI_PointsToBSpline`, `HArray1_gp_Pnt` | `curve_fit::rebuild_within` (refit of a curve); kernel least squares `approx_knots` behind it | have-partial | No ops entry that takes a point list and a tolerance; no smoothing weights. Workaround: `ep_curve` then `rebuild_within`. |
| C7 | Helix (cylindrical or conical) | 1 | `BRepBuilderAPI_MakeEdge`, `BRepLib`, `Geom2d_Line`, `Geom2d_TrimmedCurve`, `Geom_ConicalSurface`, `Geom_CylindricalSurface`, `Geom_Surface`, `gp_Ax3` | `solidcore::primitive::api_curves::create_helix` (`HelixParams`: radius start/end, turns, handedness, tolerance); ops uses helices only inside sweeps (`sweep::controlled::Piece::Helix`, `sweep::screw_sweep`) | kernel-has-not-ops | No ops call returning a helix `Curve`. The kernel's is a cubic B-spline within a tolerance (build123d's is exact on the cylinder via a 2D line pcurve). |
| C8 | Edge as a trimmed curve: trim, trim to length, reverse, extend | 6 | `BRep_Tool`, `BRepBuilderAPI_MakeEdge`, `Geom_TrimmedCurve`, `TopoDS_Edge`, `GeomAPI_ProjectPointOnCurve`, `TopoDS`, `GCPnts_AbscissaPoint`, `GeomAdaptor_Curve` | record curve + interval; `curve::point_at_arc_length`, `curve::extend_curve`, `curve_knots::split_at`, `curve_fit::edge_as_curve`, `ops::Body::edge_curve` | have-partial | No reverse-a-curve op (a reversed interval/flag in the binding covers it); `edge_as_curve` refuses rational (arc) edges. |
| C9 | Join edges into one curve / wire to B-spline | 1 | `BRepBuilderAPI_MakeEdge`, `BRepTools_WireExplorer`, `BRep_Tool`, `GeomConvert_CompCurveToBSplineCurve`, `Geom_TrimmedCurve` | `curve::join_curves` | have | - |
| C10 | Curve conversion: to B-spline, approximate, recognise line/circle/ellipse (to_analytic) | 2 | `BRepBuilderAPI_MakeEdge`, `GeomAbs_C2`, `GeomConvert_ApproxCurve`, `Geom_TrimmedCurve`, `ElCLib`, `ShapeAnalysis_CanonicalRecognition`, `gp_Ax2`, `gp_Circ` | `curve_fit::{rebuild, rebuild_within}`; record `Curve` forms; recognition: kernel `Curve::is_linear`, `solidcore::prism::arc_conversion::recognized_path` (planar arcs, exposed as `ops::dxf::export::recognized_path`) | have-partial | No general recognise-circle/ellipse-in-a-spline query in ops. |

### Curve queries

| ID | Capability | Fns | OCCT classes | solidcore | Verdict | Missing / note |
|---|---|---:|---|---|---|---|
| Q1 | Point, tangent, derivatives, curvature at a parameter | 7 | `BRepAdaptor_Curve`, `BRepAdaptor_CompCurve` | `eval_curve::ExactCurve::{point, derivs, at, jet}`; `query::Query::edge_at`; `bspline` | have | - |
| Q2 | Arc length, parameter at length, evenly spaced positions | 2 | `BRepAdaptor_Curve`, `GCPnts_AbscissaPoint` | `curve::{arc_length, point_at_arc_length, samples_at_fractions}`; `Body::edge_length` | have | - |
| Q3 | Closest point / parameter of a point on a curve or wire | 6 | `BRep_Tool`, `TopExp`, `TopoDS_Edge`, `TopoDS_Vertex`, `BRepAdaptor_Curve`, `GCPnts_AbscissaPoint`, `ElCLib`, `gp_Circ` | `curve::{closest_point, closest_point_over}`; `Body::edge_closest_point`; `query::Query::edge_distance` | have | - |
| Q4 | Curve/curve intersection points (2D and 3D) | 1 | `BRepBuilderAPI_MakeFace`, `BRep_Tool`, `Geom2dAPI_InterCurveCurve`, `Geom2d_Curve`, `TopLoc_Location` | `curve::crossings` (in space, or seen along a direction) | have | - |
| Q5 | Curve/plane and curve/face intersection points | 0 | - | `curve::{plane_section, plane_crossings, piece_plane_crossings}`; curve/face: `Body::closest_to_curve` at zero distance, `curve::curve_surface_deviation` | have | No direct caller in the survey (reached through `Plane`/`Edge` helpers); listed because `intersect()` needs it. |
| Q6 | Sampling by deflection (GCPnts) | 1 | `BRepAdaptor_CompCurve`, `BRepAdaptor_Curve`, `GCPnts_QuasiUniformDeflection`, `GCPnts_UniformDeflection`, `GeomAbs_C2`, `GeomAbs_C3`, `GeomAbs_CN` | `solidcore_tess::curve_points` at a `MeshTolerance`; `query::Query::edge_points(e, sag)` | have | - |
| Q7 | Moving frames along a curve (Frenet, corrected Frenet) | 3 | `GeomFill_TrihedronLaw`, `GeomFill_CorrectedFrenet`, `GeomFill_Frenet`, `BRepAdaptor_CompCurve`, `BRepAdaptor_Curve`, `Standard_ConstructionError`, `TopLoc_Location`, `gp_Ax3` | `eval_curve::ExactCurve::jet` (point, unit tangent, curvature vector); rotation-minimising frames exist only inside sweeps (`SweepFrame::Follow`; `sweep::sweep_placed` returns the placements at start, middle and end) | have-partial | No ops call returning a frame at a parameter. Frenet's frame from the jet is plain maths; a corrected-Frenet (rotation-minimising) frame at an arbitrary parameter is missing. |
| Q8 | Curve type and analytic parameters (radius, centre, axis, focal) | 3 | `BRepAdaptor_CompCurve`, `GeomAbs_Circle`, `BRepBuilderAPI_MakeEdge` | record `Curve` variant fields; `label::{edge_curve_interval, curve_interval}`; `datum::{edge_line, edge_circle, curve_circle}` | have | - |
| Q9 | Length and centre of mass of edges/wires | 2 | `BRepGProp`, `GProp_GProps` | length: `curve::arc_length`, `Body::edge_length` | have-partial | No centroid of a curve (kernel has face/region centroids only). |
| Q10 | Plane of a planar wire (BRepLib_FindSurface) and wire normal | 1 | `BRepLib_FindSurface`, `Geom_Plane` | `curve_plane::plane_of` | have | - |

### Wires

| ID | Capability | Fns | OCCT classes | solidcore | Verdict | Missing / note |
|---|---|---:|---|---|---|---|
| W1 | Wire from edges: order, connect, close, edges_to_wires, wires as bodies | 8 | `TopoDS_Wire`, `BRepBuilderAPI_MakeWire`, `HSequence_TopoDS_Shape`, `ShapeAnalysis_FreeBounds`, `TopoDS`, `Standard_ConstructionError`, `TopoDS_Compound`, `BRepBuilderAPI_DisconnectedWire` | chains of record curves in the binding; `sweep::curves_meet` (certified end meets), `tangent::curve_chain_ordered`; record `Shell::Wire` | have-partial | Wire edges as bodies: record schema has wire shells and the kernel has `topology::brep::p3::make_wire_edge`, but `solidcore-convert` refuses wire shells (`Unsupported::NotYet`) and ops has no builder. Free wires must live in the binding as curve chains. |
| W2 | Planar 2D offset of wires (arc / intersection joins, open or closed, both sides) | 2 | `BRepOffsetAPI_MakeOffset`, `BRepBuilderAPI_MakeFace`, `GeomAbs_JoinType`, `TopoDS_Compound`, `TopoDS_Wire`, `Standard_ConstructionError`, `Standard_Failure`, `StdFail_NotDone` | `curve::offset_planar` (one curve, rounded corners); kernel `primitive::api_primitives::create_offset_profile` (closed profiles, round or extended corners, left/right/both) | have-partial | Not in ops for chains/profiles; intersection (extended) corners only in the kernel; open chains with both sides and end caps missing. |
| W3 | 2D fillet and chamfer of wire/face corners (BRepFilletAPI_MakeFillet2d, wire corner fillet) | 8 | `TopExp`, `TopoDS`, `BRepBuilderAPI_MakeVertex`, `BRepBuilderAPI_MakeWire`, `TopoDS_Shape`, `BRepFilletAPI_MakeFillet2d`, `BRepTools`, `IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher` | closest: `sketch_arc::tangent_arc_centre`, `measure::{tangent_contact_line_circle_2d, tangent_contact_circle_circle_2d}`; 3D `blend` on a planar face's sheet does not apply | missing | Corner fillet of two curves (trim both, insert arc) and corner chamfer, on lines, arcs and splines. |
| W4 | Tangent constructions (Geom2dGcc: lines/circles tangent to curves, on curves, with radius) | 18 | `TopoDS_Edge`, `gp_Pnt2d`, `gp_Circ2d`, `Geom2dGcc_QualifiedCurve`, `Geom2d_Curve`, `Geom2d_Circle`, `Geom2d_CartesianPoint`, `BRepAdaptor_Curve` | closest: `sketch_arc::{three_point_circle, tangent_arc_centre, bisector_centre}`, `measure::tangent_contact_*` | missing | Solver for lines tangent to two curves, circles tangent to 2-3 curves / with radius / with centre on a curve, with qualifiers (enclosing/enclosed/outside). |
| W5 | Split an edge or wire at a point/parameter | 1 | `BOPAlgo_Splitter`, `TopExp_Explorer`, `TopoDS`, `TopoDS_Edge` | `curve_knots::split_at`; record intervals; `trim::split_edges_at` on bodies | have | - |
| W6 | Fix wire (small edges, gaps, reorder) | 1 | `ShapeFix_Wireframe`, `TopoDS_Wire` | `sweep::curves_meet`, `curve::join_curves`; body-level `heal::*` | have-partial | No free-curve chain healer (gap closing, tiny-edge removal). |

### Faces

| ID | Capability | Fns | OCCT classes | solidcore | Verdict | Missing / note |
|---|---|---:|---|---|---|---|
| F1 | Planar face from wires, with holes | 6 | `BRepBuilderAPI_MakeFace`, `TopoDS_Face`, `BRep_Tool`, `gp_Pln`, `TopoDS_Shape`, `BRepLib_FindSurface`, `ShapeFix_Face`, `ShapeFix_Shape` | `sweep::planar_faces` (closed loops, `SmApiCreatePlanarFaces`); holes also by `boolean::boolean2d` difference or `prism::planar_regions_boolean` | have | - |
| F2 | Face on a given surface bounded by curves on it; holes; UV write (pcurves); without_holes | 22 | `TopoDS`, `BRepBuilderAPI_MakeFace`, `BRep_Tool`, `Geom_Surface`, `BRep_Builder`, `TopLoc_Location`, `TopoDS_Vertex`, `BRepBuilderAPI_MakeEdge` | record face (surface + edges + uses) -> `Body::from_record` / `from_record_bare` (kernel makes the trims); `pcurve::pcurves`; `trim::split_face_by_curves`; `untrim::untrim_face`; `develop::fold` (flat region onto a developable surface) | have-partial | No single 'face from surface + 3D loops' op; non-developable UV mapping (exponential map) is the binding's. |
| F3 | Ruled surface between two edges | 1 | `BRepFill` | `surface::ruled` | have | - |
| F4 | Filling / N-sided patch / surface through boundary and constraint curves (BRepOffsetAPI_MakeFilling) | 3 | `BRepOffsetAPI_MakeFilling`, `GeomAbs_C0`, `Standard_ConstructionError`, `Standard_Failure`, `Standard_NoSuchObject`, `StdFail_NotDone`, `gp_Pnt`, `GeomAbs_G1` | `surface::{boundary, n_sided}`, `network::boundary_surface` (curves, points, body edges with their faces) | have-partial | No point constraints inside the patch and no per-edge G1/G2 continuity order as in MakeFilling; holes added afterwards by F2/trim. |
| F5 | Surface from poles (Bezier surface) | 1 | `BRepBuilderAPI_MakeFace`, `Geom_BezierSurface`, `HArray2_double`, `HArray2_gp_Pnt`, `Precision` | record `Surface::{Spline, RationalSpline}` built directly | have | - |
| F6 | Surface interpolating / approximating a grid of points | 1 | `BRepBuilderAPI_MakeFace`, `GeomAPI_PointsToBSplineSurface`, `HArray2_gp_Pnt`, `Precision` | closest: interpolate rows with `curve_fit::ep_curve` and skin with `sweep::loft_sheet` or `network::gordon` | missing | No surface interpolation/approximation of a point grid. |
| F7 | Gordon surface from a curve network | 1 | `Array1_double`, `Array1_gp_Pnt`, `Array1_int`, `BRepAdaptor_Curve`, `BRepBuilderAPI_MakeFace`, `BRep_Tool`, `GeomAbs_CurveType`, `Geom_BSplineCurve` | `network::gordon` | have | - |
| F8 | Sew faces into a shell or solid | 6 | `TopoDS_Face`, `TopoDS_Shell`, `BRepBuilderAPI_Sewing`, `BRep_Builder`, `TopoDS`, `TopoDS_Shape`, `Standard_ConstructionError`, `TopoDS_Solid` | `stitch::{sew, stitch, gather}` | have | - |
| F9 | Reverse a face/shell (Complemented) | 1 | - | `Body::turn_over`, `surface::reverse_sheet` | have | - |
| F10 | A face of a solid as a sheet body | 0 | - | `trim::remove_faces` (drop the others), or a record holding that face -> `Body::from_record` | have-partial | No direct 'copy face out' op; both routes work. No direct caller in the survey: needed wherever a selected face becomes a free `Face`. |

### Face queries

| ID | Capability | Fns | OCCT classes | solidcore | Verdict | Missing / note |
|---|---|---:|---|---|---|---|
| S1 | Surface evaluation: point/normal/derivatives at (u,v), parameters of a point, location_at | 9 | `BRep_Tool`, `gp_Pnt`, `gp_Vec`, `Geom_Surface`, `BRepTools`, `TopoDS_Face`, `BRepAdaptor_Surface`, `GeomAPI_ProjectPointOnSurf` | `eval_surface::ExactSurface`, `face_surface::FaceSurface::{point, normal, closest_point}`, `query::Query::{face_uv, face_normal}`, `probe::SurfaceEvaluator` | have | - |
| S2 | Surface type and parameters (radius, axis, apex angle, extrusion direction, planarity) | 16 | `BRepAdaptor_Surface`, `TopoDS_Face`, `gp_Pln`, `BRep_Tool`, `gp_Pnt`, `gp_Vec`, `TopoDS_Edge`, `gp_Ax3` | record `Surface` variants; `face_surface::Exact`; `datum::{face_axis, face_centre, face_analytic}`; NURBS recognition: kernel `BSplineSurface::recognised_analytic`, `solidcore_convert::recognised` | have-partial | Planarity/analytic recognition of a NURBS face is kernel-only; no extrusion-surface kind in the record (extrusions of splines are `Surface::Spline`). |
| S3 | Face curvature and convexity | 1 | `BRepAdaptor_Surface`, `BRepGProp_Face`, `BRepLProp_SLProps`, `BRepTools`, `gp_Dir`, `gp_Pnt`, `gp_Vec` | `Body::face_principal_curvatures_at`, `continuity::principal_curvatures` | have | - |
| S4 | Point in face (2D classification) | 2 | `TopAbs_State`, `BRepClass_FaceClassifier`, `gp_Pnt2d`, `BRepBuilderAPI_MakeFace`, `IntTools_FClass2d`, `gp_Pln` | `Body::{point_on_face, point_within_face_outline}`, `probe::Probe::lies_on_face`, `query::Query::face_contains` | have | - |
| S5 | Face normal at a 3D point | 3 | `BRepGProp_Face`, `GeomAPI_ProjectPointOnSurf`, `gp_Pnt`, `gp_Vec`, `BRep_Tool`, `TopoDS_Face` | `Body::face_normal_at_point` | have | - |
| S6 | UV bounds of a face | 3 | `BRepTools`, `Geom_Surface` | `face_surface::FaceSurface::domain`, `eval_surface::extent` | have | - |
| S7 | Face area and centroid | 2 | `gp_Pnt`, `BRepGProp`, `GProp_GProps`, `TopoDS_Face` | `Body::{face_area, face_centroid}` | have | - |
| S8 | Pcurves of edges on a face (UV curves) | 4 | `BRepAdaptor_Curve2d`, `gp_Pnt2d`, `gp_Vec2d`, `TopoDS_Edge`, `BRep_Tool`, `TopExp_Explorer`, `TopoDS`, `TopoDS_Face` | record uses' pcurves; `pcurve::{pcurves, exact_pcurves}` | have | - |

### Solids

| ID | Capability | Fns | OCCT classes | solidcore | Verdict | Missing / note |
|---|---|---:|---|---|---|---|
| P1 | Primitives: box, cylinder, cone, sphere, torus, wedge | 6 | `TopoDS`, `BRepPrimAPI_MakeBox`, `BRepPrimAPI_MakeCone`, `BRepPrimAPI_MakeCylinder`, `BRepPrimAPI_MakeSphere`, `BRepPrimAPI_MakeTorus`, `BRepPrimAPI_MakeWedge` | `ops::{make_box, make_cylinder, make_cone, make_sphere, make_torus, make_wedge}` | have-partial | Partial angles (sector cylinder/cone/torus, sphere latitude bounds) missing: build by `sweep::revolve` of a profile. |
| P2 | Extrude (prism) of faces, wires, edges; both directions; to a face; taper | 9 | `TopoDS`, `BRepPrimAPI_MakePrism`, `TopoDS_Face`, `BRepOffsetAPI_DraftAngle`, `Standard_Failure`, `StdFail_NotDone`, `gp_Pln`, `BRep_Tool` | `sweep::extrude` (draft angle, corner style), `prism::extrude_planar_regions`; until-next: `stop::stop_at_bodies` | have | Non-planar faces extruded as sheets need `sweep::sweep_placed` with a straight path. |
| P3 | Revolve | 3 | `BRepPrimAPI_MakeRevol`, `TopoDS` | `sweep::revolve` | have | - |
| P4 | Loft through sections (ruled, to a vertex) | 3 | `TopoDS`, `BRepOffsetAPI_ThruSections`, `TopoDS_Shape`, `TopoDS_Vertex`, `TopoDS_Wire` | `sweep::{loft, loft_sheet, loft_leaving, loft_with_ends, loft_to_point, loft_to_point_through}`; guide rails `sweep::loft_rails` | have-partial | Vertex at both ends and a non-planar end section at a vertex missing; ruled = degree 1. |
| P5 | Sweep along a path (frenet, binormal/aux mode, transition modes, multi-section) | 5 | `BRepOffsetAPI_MakePipeShell`, `TopoDS`, `gp_Ax2`, `TopoDS_Shape` | `sweep::{sweep_placed, curve_sweep}` (`SweepFrame::{Follow, Translate, Upright}`), `sweep::sweep_controlled` (orientation, twist, end scale, rails), `sweep::loft_centerline`, `sweep::sweep_stations`, `sweep::sweep_two_rails` | have-partial | Missing: true Frenet frame law (Follow is rotation-minimising), auxiliary-spine mode, transition modes at G0 path corners (transformed/right/round). |
| P6 | Extrude with rotation (twist), screw | 1 | `BRepAlgoAPI_Cut`, `BRepOffsetAPI_MakePipeShell`, `Standard_TypeMismatch`, `TopoDS`, `TopoDS_Shape`, `TopoDS_Wire` | `sweep::sweep_controlled` (twist), `sweep::screw_sweep` | have | - |
| P7 | Solid from a closed shell | 2 | `TopoDS_Solid`, `BRep_Builder`, `TopoDS_Iterator`, `TopoDS_Shell`, `ShapeFix_Solid` | `stitch::stitch` (orients outward when faces close) | have | - |
| P8 | Draft prism up to a face (BRepFeat_MakeDPrism) | 1 | `BRepFeat_MakeDPrism`, `TopoDS_Face`, `TopoDS_Shape`, `TopoDS_Solid` | `sweep::extrude` with draft + `stop::stop_at_bodies` / boolean | have-partial | No single feature op. |

### Modelling

| ID | Capability | Fns | OCCT classes | solidcore | Verdict | Missing / note |
|---|---|---:|---|---|---|---|
| M1 | Booleans on solids: fuse, cut, common, n-ary | 10 | `List_TopoDS_Shape`, `BRepAlgoAPI_Fuse`, `BRepAlgoAPI_Cut`, `BRepAlgoAPI_BooleanOperation`, `BRepAlgoAPI_Common`, `BRepAlgoAPI_Splitter`, `TopoDS_Compound`, `BOPAlgo_GlueEnum` | `boolean::{boolean, boolean_with, union_all}` | have-partial | No fuzzy value or glue option. |
| M2 | Booleans on sheets, wires and mixed dimensions | 2 | `BRepAlgoAPI_Common`, `BRepAlgoAPI_Section`, `BRepBuilderAPI_MakeFace` | `boolean::boolean2d` (planar sheets on one plane), `boolean::imprint`, `trim::{trim_sheet, split_sheet}`; curves: `curve::crossings` + `curve_knots::split_at` | have-partial | No general non-planar sheet boolean or wire boolean. |
| M3 | Split a shape by a plane, face or shape (Splitter), keep one or both sides | 8 | `TopoDS_Shape`, `TopoDS`, `TopoDS_Face`, `BRepAlgoAPI_Common`, `BRepAlgoAPI_Splitter`, `BRepBuilderAPI_MakeFace`, `BRepGProp`, `BRepGProp_Face` | `split::{split_body, split_body_by_sheet, split_faces}`, `trim::{split_sheet, trim_sheet}` | have | - |
| M4 | Section: intersection curves of a shape with a plane or shape | 1 | `BRepAlgoAPI_Section`, `TopAbs_ShapeEnum`, `TopExp_Explorer`, `TopoDS_Shape` | `prism::plane_section_regions` (body by plane, closed regions), `sweep::face_section` (face by plane), `surface_intersection::intersect` (two patches) | have-partial | No body-by-body or sheet-by-plane section returning edges; workaround `boolean::imprint_edges` + reading the new edges. |
| M5 | Fillet (3D edges), max fillet radius | 3 | `BRepFilletAPI_MakeFillet`, `Standard_Failure`, `StdFail_NotDone`, `ChFiDS_ErrorStatus`, `TopoDS_Edge` | `blend::{blend, blend_with}` (`Blend` round), `blend::largest_that_fits`, variable: `blend::fillet_variable` | have | - |
| M6 | Chamfer (3D edges: equal, two distances, distance-angle) | 1 | `BRepFilletAPI_MakeChamfer`, `IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher`, `Standard_Failure`, `StdFail_NotDone`, `TopExp`, `TopoDS` | `blend::blend` (chamfer), `blend::{chamfer_sides, chamfer_sides_facing}` | have | - |
| M7 | Shell / hollow / offset solid (arc or intersection joins) | 2 | `BRepOffsetAPI_MakeThickSolid`, `GeomAbs_JoinType`, `List_TopoDS_Shape`, `BRepBuilderAPI_MakeSolid`, `Standard_Failure`, `StdFail_NotDone`, `TopoDS` | `offset::{shell, shell_with}` (opened faces, convex edges extended = intersection joins), `offset::offset_solid(body, distance, round)` (closed offset, arc or intersection joins) | have-partial | A shell with opened faces and rounded (arc) joins is missing; build123d defaults to arc joins. |
| M8 | Offset of a face/sheet | 2 | `BRepOffset_MakeOffset`, `TopoDS_Face`, `TopoDS_Shape`, `BRepOffset_Skin`, `GeomAbs_Intersection` | `offset::{offset_sheet, offset_surface}` | have | - |
| M9 | Thicken a sheet | 1 | `BRepOffset_MakeOffset`, `BRepOffset_Skin`, `GeomAbs_Intersection`, `StdFail_NotDone`, `TopoDS` | `offset::{thicken, thicken_closed}` | have | - |
| M10 | Draft faces | 1 | `BRepOffsetAPI_DraftAngle`, `StdFail_NotDone`, `TopoDS` | `offset::draft` | have | - |
| M11 | Project curves onto faces/shapes (parallel, conical, normal) | 3 | `BRepProj_Projection`, `TopoDS_Compound`, `BRepExtrema_DistShapeShape`, `TopoDS_Wire`, `gp_Dir`, `gp_Pnt` | `sweep::project_curves` (parallel, one face), `sweep::drop_curves` (square to the surface), `spline_projection::{project_curve, project_edges}` | have-partial | Conical (from a point) projection missing; projecting onto a whole shape means looping faces and joining pieces in the binding. |
| M12 | Project/shadow a curve onto a plane | 1 | `BRepBuilderAPI_MakeEdge`, `BRep_Tool`, `GeomProjLib`, `Geom_Plane`, `Geom_TrimmedCurve`, `Standard_Failure`, `StdFail_NotDone`, `gp_Ax3` | `spline_projection::{project_curve, project_edges}` (a curve or record edges onto a plane, exact form kept); an oblique projection is an affine map for `curve::transform` | have | - |
| M13 | Split a face or shell by a wire on it (BRepFeat_SplitShape) | 1 | `BRepFeat_SplitShape`, `List_TopoDS_Shape`, `Sequence_TopoDS_Shape`, `TopoDS_Shell` | `trim::{split_face_by_curves, trim_by_dropped_curves}` | have | - |
| M14 | Clean: merge faces on one surface (UnifySameDomain) | 1 | `ShapeUpgrade_UnifySameDomain` | `stitch::{merge_faces, merge_faces_with}` | have | - |
| M15 | Heal / fix shapes (ShapeFix_Shape, ShapeFix_Solid, ShapeFix_Face) | 2 | `ShapeFix_Shape`, `TopoDS_Shape` | `heal::{heal_tolerance_defects, repair_bad_gaps, heal_curve_cusps, heal_periodic_seams}`; `stitch::stitch` for solid-from-shell | have-partial | No catch-all fix; orientation fixes come from stitch/orient. |
| M16 | Convert all geometry to B-splines (ShapeCustom) | 1 | `ShapeCustom`, `ShapeCustom_RestrictionParameters` | `surface_cvs::{control_net, face_surface_net}` (a face's B-spline net, analytic sheets included) | have-partial | No whole-body convert-to-NURBS op. |
| M17 | Offset a face's boundary within its surface (UV offset) | 6 | `BRepAdaptor_Surface`, `BRep_Tool`, `TopLoc_Location`, `BRepBuilderAPI_MakeFace`, `Geom_RectangularTrimmedSurface`, `TopoDS` | `curve::offset_on_surface` (geodesic offset of a curve on a sheet), `develop::{flatten, fold}` for developable faces | have-partial | Loop offset with corner handling on a curved face missing; corner trimming done in the binding. |
| M18 | Unfold / develop sheet metal (planar + cylindrical faces) | 11 | `TopoDS`, `TopoDS_Edge`, `TopoDS_Face`, `BRepAdaptor_Surface`, `BRepBuilderAPI_MakeFace`, `BRep_Tool`, `TopoDS_Wire`, `BRepTools` | `develop::{flatten, flatten_faces, fold, fold_sew}` | have | - |
| M19 | Remove faces | 0 | - | `trim::remove_faces` | have | No direct caller in the survey; the F10 route. |
| T1 | Transform shapes: move, rotate, mirror, uniform and non-uniform scale, general matrix | 9 | `gp_Trsf`, `BRepBuilderAPI_Transform`, `TopoDS_Shape`, `TopLoc_Location`, `Bnd_Box`, `TopAbs_ShapeEnum`, `TopoDS`, `gp_Ax2` | `Body::transform` (affine; reflections mirror; non-uniform scale/shear turns geometry into NURBS), `curve::transform`; maps from `ops::affine::{translation, rotation, scaling, reflection, then}` | have | - |

### Measure

| ID | Capability | Fns | OCCT classes | solidcore | Verdict | Missing / note |
|---|---|---:|---|---|---|---|
| Q20 | Mass properties: volume, area, centre, inertia matrix, principal axes, static moments, radius of gyration | 11 | `GProp_GProps`, `BRepGProp`, `TopAbs_ShapeEnum`, `TopoDS_Shape`, `ShapeFix_Solid` | `Body::{mass_properties, volume, area}` (`MassPropertiesEstimate`: centroid, moments, products, tensor); eigen solve in `solidcore-numerics` | have | Principal axes and gyration radii are plain maths on the tensor. |
| Q21 | Axis-aligned bounding box | 6 | `Bnd_Box`, `TopoDS_Shape`, `BRepBndLib`, `BRepTools` | `Body::bounds` (exact), `Body::loose_bounds` | have-partial | Box of a free curve: none in ops (only bodies); OCCT optimal/tight flags map to `bounds`. |
| Q22 | Oriented bounding box (Bnd_OBB) | 2 | `Bnd_OBB`, `BRepBndLib`, `TopoDS_Shape` | closest: `affine::{extent_along, along_own_axes}` (box along given axes), inertia axes from `mass_properties` | missing | No minimal oriented box. |
| Q23 | Distance between shapes and closest points | 3 | `BRepExtrema_DistShapeShape`, `BRepBuilderAPI_MakeVertex`, `TopoDS_Shape`, `gp_Pnt` | `contact::boundary_distance` (bracket), `Body::{closest_faces, closest_to_point, closest_to_curve, closest_to_segment}` | have-partial | Free curve to free curve minimum distance missing; per-pair calls only. |
| Q24 | Point in solid (classification) | 2 | `BRepClass3d_SolidClassifier`, `gp_Pnt`, `TopoDS_Face` | `Body::{classify_point, classify_points}` | have | - |
| Q25 | Validity check | 1 | `BRepCheck_Analyzer` | `Body::check` (`CheckReport`) | have | - |
| Q26 | Manifold test | 1 | `BRep_Tool`, `IndexedDataMap_TopoDS_Shape_List_TopoDS_Shape_TopTools_ShapeMapHasher`, `ShapeAnalysis_Shell`, `TopExp`, `TopoDS` | `Body::is_manifold_solid`; open edges `stitch::open_edges` | have | - |
| Q27 | Touch / contact between shapes | 2 | `BRepExtrema_DistShapeShape`, `BRepAlgoAPI_Common`, `BRepGProp_Face`, `gp_Pnt`, `gp_Vec` | `contact::{meets, boundary_distance, flush_contact_points}` | have | - |
| Q28 | Ray / axis against faces | 2 | `BRepIntCurveSurface_Inter`, `gce_MakeLin` | `Body::{face_hits_by_ray, fire_ray, fire_rays}` | have | - |
| Q29 | Edge convexity (dihedral) and vertex convexity | 5 | `TopoDS_Face`, `BRepAdaptor_Curve`, `BRep_Tool`, `TopAbs_Orientation`, `TopoDS_Edge`, `gp_Pnt`, `gp_Vec`, `BRepGProp_Face` | `Body::{crease_turns, material_sides_at, face_normal_at_edge}`, `tangent::edges_smooth_ordered` | have | - |
| Q30 | Continuity between connected edges (C0/G1/G2) | 1 | `BRepAdaptor_Curve`, `BRepLProp`, `BRep_Tool`, `GeomAbs_C0`, `GeomAbs_C1`, `GeomAbs_C2`, `GeomAbs_G1`, `GeomAbs_G2` | `joint_turn::joint_turn`, `continuity::continuity_report`, `tangent::curve_chain_ordered` | have | - |

### Exchange

| ID | Capability | Fns | OCCT classes | solidcore | Verdict | Missing / note |
|---|---|---:|---|---|---|---|
| X1 | STEP export with names, colours, assemblies | 2 | `TCollection_ExtendedString`, `TDF_Label`, `TDataStd_Name`, `TDocStd_Document`, `TopExp_Explorer`, `XCAFApp_Application`, `XCAFDoc_ColorType`, `XCAFDoc_DocumentTool` | `solidcore_step::write::product::{products, bodies, solidcore_bodies}` | have | Layers written as presentation layers. |
| X2 | STEP import with names, colours, assemblies | 1 | `BRepBndLib`, `Bnd_Box`, `Quantity_ColorRGBA`, `STEPCAFControl_Reader`, `Sequence_TDF_Label`, `TCollection_AsciiString`, `TCollection_ExtendedString`, `TDF_Label` | `solidcore_record::step::product::read`, `solidcore_step::topology::read_solids`, `ops::step_assembly::placed_bodies`, `Body::from_record` | have | - |
| X3 | Serialise / pickle / copy shapes | 8 | `TopoDS_Shape`, `BinTools`, `TopLoc_Location`, `TopoDS_Vertex`, `TopoDS_CompSolid`, `TopoDS_Compound`, `TopoDS_Edge`, `TopoDS_Face` | `Body::{to_smb, from_smb}` (`file`), record serde; `Body::copy` | have | - |
| X4 | OCCT BREP text/binary file format | 2 | `BRepTools`, `BinTools`, `BinTools_FormatVersion`, `TopTools_FormatVersion`, `BRep_Builder`, `Standard_Failure`, `Storage_StreamReadError`, `TopoDS_Shape` | - | occt-only | Replace with `.smb` or record JSON; keep only if reading old OCCT files matters. |
| X5 | Tessellation: triangles, normals, UVs (incremental mesh) | 4 | `BRep_Tool`, `TopLoc_Location`, `BRepMesh_IncrementalMesh`, `TopAbs_Orientation`, `BRepTools`, `GCPnts_AbscissaPoint`, `GeomAdaptor_Curve`, `Standard_Failure` | `solidcore_tess::{plan, mesh}` -> `TessPlan::evaluate` -> `Mesh` | have | - |
| X6 | STL / 3MF / glTF writers | 3 | `BRepTools`, `IndexedDataMap_TCollection_AsciiString_TCollection_AsciiString`, `Message`, `Message_Gravity`, `Message_ProgressRange`, `RWGltf_CafWriter`, `TCollection_AsciiString`, `TDocStd_Document` | mesh from X5; file writing in Python (lib3mf stays; STL/glTF written from arrays) | have | - |
| X7 | STL / 3MF import as shapes | 2 | `BRep_Builder`, `RWStl`, `TopoDS_Face`, `gp_Trsf`, `BRepBuilderAPI_MakeFace`, `BRepBuilderAPI_MakePolygon`, `BRepBuilderAPI_MakeSolid`, `BRepBuilderAPI_Sewing` | `mesh_fit::{reconstruct_mesh, repair_mesh}`, `faceted_exchange::component_shells`, `stitch::sew` | have-partial | No triangulation-only face (Poly_Triangulation face) concept: a mesh becomes a faceted B-rep. |
| X8 | SVG / DXF export of curves (arcs, ellipses, B-spline to Bezier) | 10 | `gp_Dir`, `gp_Pnt`, `gp_Vec`, `Geom_BSplineCurve`, `gp_XYZ`, `GeomConvert`, `GeomConvert_BSplineCurveToBezierCurve`, `Geom_BezierCurve` | record curves; `spline::bezier_pieces`; `ops::dxf::export` | have | - |
| X9 | SVG import (ocpsvg) | 1 | `ColorAndLabel`, `TopoDS_Face`, `TopoDS_Wire`, `import_svg_document` | curves as record `Curve`s, faces via F1 | pure-python | ocpsvg builds OCCT shapes and must be replaced by a path -> curve converter. |
| X10 | VTK conversion | 2 | `vtkPolyDataNormals`, `vtkTriangleFilter`, `vtkXMLPolyDataWriter` | - | occt-only | Rebuild from the X5 mesh if needed. |
| X11 | Hidden-line projection (HLRBRep) for drawings | 2 | `BRepLib`, `HLRAlgo_Projector`, `HLRBRep_Algo`, `HLRBRep_HLRToShape`, `gp_Ax2`, `TopAbs_ShapeEnum`, `TopExp_Explorer`, `gp_Ax1` | `hlr::{prepare, hidden_lines, hidden_lines_on}` (orthographic) | have-partial | Perspective (focus) projection missing. |
| X12 | Silhouettes of curved faces (Contap) and split by silhouette | 6 | `gp_Pnt`, `BRepAdaptor_Surface`, `BRepTopAdaptor_TopolTool`, `Contap_IType`, `Contap_Line`, `Contap_Contour`, `gp_Vec`, `BRepBuilderAPI_MakeEdge` | `hlr::silhouettes` (orthographic view); `trim::split_face_by_curves` | have-partial | Silhouette from an eye point (perspective) missing. |
| X13 | Text: fonts and glyph outlines to faces | 8 | `Font_SystemFont`, `TCollection_AsciiString`, `Font_FA_Bold`, `Font_FA_BoldItalic`, `Font_FA_Italic`, `Font_FA_Regular`, `Font_FontMgr`, `Sequence_TCollection_HAsciiString` | closest: glyph outlines from fontTools as Bezier curves (C4) -> `sweep::planar_faces` | missing | Not a kernel job; font management is the binding's. |
| X14 | Non-OCCT library calls caught by the survey (lib3mf, ElementTree, files) | 23 | - | - | pure-python | False positives of the CamelCase rule. |

### History

| ID | Capability | Fns | OCCT classes | solidcore | Verdict | Missing / note |
|---|---|---:|---|---|---|---|
| H1 | Per-operation history: modified / generated / deleted sub-shapes | 28 | `TopoDS_Shape`, `BRepTools_History`, `List_TopoDS_Shape`, `Map_TopoDS_Shape_TopTools_ShapeMapHasher`, `DataMap_TopoDS_Shape_TopoDS_Shape_TopTools_ShapeMapHasher`, `IndexedMap_TopoDS_Shape_TopTools_ShapeMapHasher`, `TopExp`, `BRepAlgoAPI_BuilderAlgo` | `history::{recorded, recorded_into}` (`History`: faces and edges of one operand, `Made::{Offset, Local, Plain}`), `provenance::{attach, carried}` for any operation incl. two-operand booleans | have-partial | No vertex history; 'generated from an edge/vertex' only for offsets and some sweeps (`sweep_controlled` `SweptFaces`, `loft_sheet` traces). |

## Ranked solidcore gaps

Ranked by the number of build123d functions that touch OCCT for the capability (first number), then by how much
public API sits on it. `missing` and `kernel-has-not-ops` gaps block their functions outright; for
`have-partial` rows only the named part is blocked.

| # | ID | Gap | Fns | Public build123d API behind it | What exactly is missing | Closest existing piece |
|---:|---|---|---:|---|---|---|
| 1 | H1 | Per-operation history | 28 | every builder's `Select.LAST`/`Select.NEW` and `lasts`/`news`, `ShapeHistory`, `Trace`, `Shape.fuse`/`cut`/`clean` histories, `Wire` fillet corner bookkeeping | One history call that covers every operation with both operands: modified/generated/deleted for faces, edges and **vertices**; "generated from an edge or vertex" for extrude, revolve, sweep, loft and booleans' new section edges | `history::{recorded, recorded_into}` (one operand, faces and edges), `provenance::{attach, carried}` (works through booleans), `sweep::sweep_controlled` `SweptFaces`, `sweep::loft_sheet` traces |
| 2 | F2 | Face on a given surface bounded by curves (UV write, wrap, holes) | 22 | `Face.wrap`, `Face.wrap_faces`, `Face.uv_frame`, `UVFrame.{lift, punch, write_edge, write_wire, write_face}`, `Face.make_holes`, `Face.without_holes`, `project_to_shape` | An ops call "face on this surface bounded by these loops" taking 3D curves (or pcurves) and returning a one-face sheet | build a record face (surface + edges + uses) and `Body::from_record_bare` (kernel makes the trims); `trim::split_face_by_curves`; `develop::fold` for developable surfaces; `untrim::untrim_face` |
| 3 | W4 | Tangent constructions | 18 | `Edge.make_constrained_arcs`, `Edge.make_constrained_lines`, the corner solve of `Wire.fillet_2d`/`Face.fillet_2d` | 2D solver for lines tangent to two curves or at an angle, circles tangent to two or three curves, tangent with a radius, tangent with centre on a curve or at a point, with qualifiers (enclosing, enclosed, outside), on lines, arcs and splines | `sketch_arc::{tangent_arc_centre, three_point_circle, bisector_centre}`, `measure::{tangent_contact_line_circle_2d, tangent_contact_circle_circle_2d}`, `curve::crossings`, `curve::closest_point` |
| 4 | S2 | Analytic recognition of faces | 16 | `Face.is_planar`, `geom_type`, `ShapeList.filter_by(GeomType)`, `Face.radius`, `axis_of_rotation`, `semi_angle`, `extrusion_direction`, `Plane(face)` | An ops query "which analytic surface is this NURBS face, if any" (plane, cylinder, cone, sphere, torus, revolution, extrusion) and an extrusion-surface kind (or direction) in the record | kernel `BSplineSurface::recognised_analytic`, `solidcore_convert::recognised`; `face_surface::Exact`; `datum::{face_axis, face_centre, face_analytic}` |
| 5 | V4 | Placement without copying geometry | 11 | `Shape.located`, `moved`, `locate`, `move`, `Compound` children placement | Bodies carry no location: every placed copy is a deep copy plus `Body::transform` | keep a location in the binding and apply `Body::transform` on a copy when the kernel needs the body; `step_assembly::placed_bodies` for assemblies |
| 6 | M1 | Boolean options | 10 | `Shape.fuse(glue=…, tol=…)`, `Compound.__add__` (fuzzy) | Fuzzy tolerance and glue mode | `boolean::{boolean, boolean_with, union_all}` (exact, with retries) |
| 7 | W1 | Wires as bodies | 8 | `Wire(...)`, `Wire.combine`, `edges_to_wires`, `Wire.stitch`, `Edge + Edge`; any boolean or section with a wire operand | Conversion of record wire shells (`Shell::Wire`) to the kernel and an ops builder for wire bodies | kernel `topology::brep::p3::make_wire_edge`; curve chains in the binding with `sweep::curves_meet`, `tangent::curve_chain_ordered`, `curve::join_curves` |
| 8 | W3 | 2D fillet and chamfer of corners | 8 | `Wire.fillet_2d`, `Wire.chamfer_2d`, `Face.fillet_2d`, `Face.chamfer_2d`, `fillet`/`chamfer` operations on sketches and lines | Corner round (trim both curves, insert the tangent arc) and corner chamfer for lines, arcs and splines in a plane, and the 3D wire-corner fillet | W4's solver; `sketch_arc::tangent_arc_centre` for line-line corners |
| 9 | X13 | Text | 8 | `Text`, `Compound.make_text`, `FontManager.*`, joint `symbol`s | Fonts and glyph outlines (not a kernel job) | fontTools outlines -> `Curve::Spline` (quadratic/cubic Beziers) -> `sweep::planar_faces` |
| 10 | X12 | Silhouettes from an eye point | 6 | `Viewer.contour`, `contour_edges`, `silhouette_edges`, `visible_faces`, `split_by_silhouette` | Perspective (point) silhouettes; per-face silhouette curves returned as edges on the face | `hlr::silhouettes` (orthographic), `trim::split_face_by_curves` |
| 11 | M17 | Offset a face boundary within its surface | 6 | `Face.offset_2d`, `offset_face_2d` | Offset of a closed loop on a curved face with corner handling (round/extend) and self-intersection trimming | `curve::offset_on_surface` (one curve, geodesic), `develop::{flatten, fold}` for developable faces |
| 12 | C8 | Edge as trimmed curve, rational edges | 6 | `Edge.trim`, `trim_to_length`, `reversed`, `_extended_to` | Reversing a record curve; `curve_fit::edge_as_curve` refuses rational (arc) edges | record intervals; `curve::extend_curve`, `curve_knots::split_at`, `curve::point_at_arc_length` |
| 13 | P1 | Partial-angle primitives | 6 | `Solid.make_cylinder/cone/sphere/torus(angle…)`, `Cylinder`, `Sphere`, `Torus` objects with angles | Sector and latitude-bounded primitives | `sweep::revolve` of the profile |
| 14 | Q21 | Bounding box of free curves | 6 | `BoundBox` of edges and wires, `find_max_dimension` | An exact box for a record curve (bodies only today) | `Body::bounds`; `affine::span_along` |
| 15 | P5 | Sweep laws | 5 | `Solid.sweep`, `sweep_multi`, `Face.sweep`, `Shell.sweep`, `sweep` operation | Frenet frame law, auxiliary-spine (aux curve) mode, transition modes at G0 path corners (transformed, right, round) | `sweep::{sweep_placed, curve_sweep, sweep_controlled, loft_centerline, sweep_stations}` |
| 16 | M11 | Conical projection | 3 | `project`, `Edge/Wire/Face.project_to_shape(center=…)`, `Shape.project_faces` | Projection of curves toward a point; one call projecting onto a whole body | `sweep::{project_curves, drop_curves}` per face |
| 17 | Q23 | Free-curve distances | 3 | `Shape.distance`, `distance_to_with_closest_points`, `distances` with edge/wire operands | Minimum distance and closest points between two free curves (not body edges) | `Body::closest_to_curve` (body vs curve), `curve::closest_point` |
| 18 | P4 | Loft between two vertices | 3 | `Solid.loft`, `Shell.loft`, `loft` operation | A vertex at both ends, and at a non-planar end section | `sweep::{loft, loft_to_point, loft_to_point_through}` |
| 19 | Q7 | Frames along a curve | 3 | `Mixin1D.location_at`, `locations`, `Edge.distribute_locations` | A rotation-minimising (corrected Frenet) frame at a parameter | `eval_curve::ExactCurve::jet` (Frenet from the jet is plain maths) |
| 20 | F4 | Filling with constraints | 3 | `Face.make_surface`, `Face.make_surface_patch` | Interior point constraints and per-edge continuity order (G0/G1/G2 to the adjacent face) | `surface::{boundary, n_sided}`, `network::boundary_surface` |
| 21 | W2 | 2D offset of chains and profiles | 2 | `Mixin1D.offset_2d`, `Face.offset_2d`, `offset` operation on sketches and lines | An ops call for open/closed chains, both sides, arc or intersection corners | `curve::offset_planar`; kernel `primitive::api_primitives::create_offset_profile` |
| 22 | C3 | Parabola, hyperbola | 2 | `Edge.make_parabola`, `Edge.make_hyperbola` | Ops constructor returning the exact rational quadratic `Curve::RationalSpline` | kernel `CurveKind::{Parabola, Hyperbola}`, `nurbs::crv_basic` conic arcs |
| 23 | Q22 | Oriented bounding box | 2 | `Shape.oriented_bounding_box`, `OrientedBoundBox` | Minimal oriented box | `affine::{extent_along, along_own_axes}`, inertia axes from `Body::mass_properties` |
| 24 | M2 | Non-planar sheet and wire booleans | 2 | `Mixin1D._intersect`, `Mixin2D._intersect` (`&`, `intersect` on edges/faces) | Booleans of curved sheets with each other and of wires | `boolean::{boolean2d, imprint}`, `trim::{trim_sheet, split_sheet}`, `curve::crossings` |
| 25 | M7 | Shell with arc joins | 2 | `Mixin3D.hollow`, `offset_3d`, `offset` operation on parts with openings | Opened shell whose convex edges are rounded | `offset::shell` (extended joins), `offset::offset_solid(round)` (closed only) |
| 26 | X11 | Perspective hidden lines | 2 | `drawing_view`, `project_to_viewport`, `Drawing` with a focus | Perspective projection | `hlr::{prepare, hidden_lines}` (orthographic) |
| 27 | Q9 | Curve centroid | 2 | `Mixin1D.center(CenterOf.MASS)` on edges and wires | Centroid of a curve | `curve::arc_length` |
| 28 | X7 | Mesh faces | 2 | `import_stl`, `Mesher.read` | A triangulation-only face; a mesh must become a faceted B-rep | `mesh_fit::reconstruct_mesh`, `faceted_exchange::component_shells`, `stitch::sew` |
| 29 | C7 | Helix curve | 1 | `Edge.make_helix`, `Helix`, `Solid.extrude_linear_with_rotation` helpers | Ops constructor for a helix `Curve` | kernel `primitive::api_curves::create_helix` |
| 30 | F6 | Surface through a grid of points | 1 | `Face.make_surface_from_array_of_points` | Surface interpolation or approximation of a point grid | interpolate rows with `curve_fit::ep_curve`, then `sweep::loft_sheet` or `network::gordon` |
| 31 | C5 | Spline interpolation options | 1 | `Edge.make_spline`, `Spline` (and everything that fits a spline through points) | Tangent at every point, caller-given parameters, periodic interpolation | `curve_fit::{ep_curve_with_ends, ep_curve_with_end_conditions, closed_cv_curve}` |
| 32 | C6 | Point approximation | 1 | `Edge.make_spline_approx` | Least-squares fit of a point list within a tolerance, degree range, smoothing | `curve_fit::{ep_curve, rebuild_within}` |
| 33 | M4 | Edge-returning sections | 1 | `section` operation, `Shape._ocp_section` | Body-by-body and sheet-by-plane intersection curves as edges | `prism::plane_section_regions`, `sweep::face_section`, `surface_intersection::intersect`, `boolean::imprint_edges` |
| 34 | C2 | 3D tangent arc | 1 | `Edge.make_tangent_arc`, `TangentArc` | Arc from a point and start tangent to an end point, in 3D | `sketch_arc::tangent_arc_centre` in the arc's plane, then `curve::arc_about` |
| 35 | M15, M16, W6, P8, C10, F10 | Small partials | 1-2 each | `Shape.fix`, `to_splines`, `Wire.fix_degenerate_edges`, `dprism`, `Edge.to_analytic` | Catch-all fix; whole-body to-NURBS; free-chain healing; one-call dprism; circle/ellipse recognition in splines; copy a face out | see the capability table |

## Function -> capability index

Every function the survey found, by file, with its line at `v0.14.0` and its capability ID.

`src/build123d/build_common.py`

- `Builder._add_to_context` (L568) -> V3
- `_PublicationService._topology_copy` (L1949) -> V3
- `_PublicationService.place` (L1985) -> V3
- `_PublicationService.publish` (L2033) -> V3

`src/build123d/build_sheet.py`

- `BuildSheet._add_to_context` (L266) -> V3

`src/build123d/drafting.py`

- `TechnicalDrawing.__init__` (L770) -> V3

`src/build123d/exporters.py`

- `Drawing.__init__` (L90) -> X11
- `ExportDXF.write` (L693) -> X14
- `ExportDXF._convert_point` (L734) -> X8
- `ExportDXF._convert_circle` (L761) -> X8
- `ExportDXF._convert_ellipse` (L789) -> X8
- `ExportDXF._convert_bspline` (L815) -> X8
- `ExportSVG._add_single_shape` (L1160) -> V5
- `ExportSVG._wire_edges` (L1250) -> V5
- `ExportSVG._wire_element` (L1276) -> X14
- `ExportSVG._path_point` (L1291) -> X8
- `ExportSVG._line_segment` (L1310) -> X8
- `ExportSVG._line_element` (L1323) -> X14
- `ExportSVG._circle_segments` (L1339) -> X8
- `ExportSVG._circle_element` (L1371) -> X14
- `ExportSVG._ellipse_segments` (L1390) -> X8
- `ExportSVG._ellipse_element` (L1423) -> X14
- `ExportSVG._bspline_segments` (L1432) -> X8
- `ExportSVG._bspline_element` (L1486) -> X14
- `ExportSVG._edge_segments` (L1514) -> X8
- `ExportSVG._group_for_layer` (L1583) -> X14
- `ExportSVG.write` (L1614) -> X14

`src/build123d/exporters3d.py`

- `_create_xde` (L81) -> X1
- `export_brep` (L276) -> X4
- `export_gltf` (L327) -> X6
- `export_step` (L432) -> X1
- `export_stl` (L521) -> X6
- `export_to_pcbway` (L654) -> X14

`src/build123d/geometry.py`

- `_canonical_quaternion_key` (L119) -> V1
- `Vector.__init__` (L208) -> V1
- `Vector.__init__` (L219) -> V1
- `Vector.X` (L266) -> V1
- `Vector.X` (L271) -> V1
- `Vector.Y` (L276) -> V1
- `Vector.Y` (L281) -> V1
- `Vector.Z` (L286) -> V1
- `Vector.Z` (L291) -> V1
- `Vector.wrapped` (L296) -> V1
- `Vector.length` (L301) -> V1
- `Vector.cross` (L305) -> V1
- `Vector.dot` (L309) -> V1
- `Vector.sub` (L313) -> V1
- `Vector.add` (L328) -> V1
- `Vector.multiply` (L348) -> V1
- `Vector.normalized` (L364) -> V1
- `Vector.get_angle` (L384) -> V1
- `Vector.get_signed_angle` (L388) -> V1
- `Vector.is_normal` (L407) -> V1
- `Vector.is_opposite` (L429) -> V1
- `Vector.is_parallel` (L452) -> V1
- `Vector.distance_to_plane` (L490) -> V1
- `Vector.to_pnt` (L581) -> V1
- `Vector.to_dir` (L585) -> V1
- `Vector.transform` (L589) -> V1
- `Vector.rotate` (L617) -> V1
- `Axis.__init__` (L728) -> V1
- `Axis.__init__` (L747) -> V1
- `Axis.position` (L822) -> V1
- `Axis.position` (L827) -> V1
- `Axis.direction` (L832) -> V1
- `Axis.direction` (L837) -> V1
- `Axis.located` (L886) -> V1
- `Axis.is_coaxial` (L893) -> V1
- `Axis.is_normal` (L916) -> V1
- `Axis.is_opposite` (L931) -> V1
- `Axis.is_parallel` (L947) -> V1
- `Axis.angle_between` (L1002) -> V1
- `Axis.reverse` (L1016) -> V1
- `BoundBox.__init__` (L1131) -> Q21
- `BoundBox.__init__` (L1135) -> Q21
- `BoundBox.__init__` (L1143) -> Q21
- `BoundBox.is_empty` (L1222) -> V1
- `BoundBox.diagonal` (L1231) -> V1
- `BoundBox.add` (L1248) -> Q21
- `BoundBox.from_topo_ds` (L1327) -> Q21
- `BoundBox._has_interior_overlap` (L1370) -> V1
- `BoundBox.covers` (L1380) -> V1
- `BoundBox.contains_properly` (L1409) -> V1
- `BoundBox.intersects` (L1425) -> V1
- `Color.__init__` (L1524) -> V2
- `Color.__iter__` (L1622) -> V2
- `Color.__str__` (L1649) -> V2
- `Color._rgb_from_str` (L1741) -> V2
- `Location.__init__` (L1915) -> V1
- `Location.__init__` (L1919) -> V1
- `Location.__init__` (L1928) -> V1
- `Location.wrapped` (L2021) -> V1
- `Location.position` (L2036) -> V1
- `Location.orientation` (L2059) -> V1
- `Location.inverse` (L2098) -> V1
- `Location.__copy__` (L2102) -> V1
- `Location.__deepcopy__` (L2106) -> V1
- `Location.__mul__` (L2128) -> V1
- `Location.__pow__` (L2165) -> V1
- `Location._key` (L2178) -> V1
- `Location.__iter__` (L2183) -> V1
- `OrientedBoundBox.__init__` (L2323) -> Q22
- `OrientedBoundBox.is_empty` (L2348) -> V1
- `OrientedBoundBox.diagonal` (L2389) -> V1
- `OrientedBoundBox.size` (L2425) -> V1
- `OrientedBoundBox.x_direction` (L2440) -> V1
- `OrientedBoundBox.y_direction` (L2452) -> V1
- `OrientedBoundBox.z_direction` (L2464) -> V1
- `OrientedBoundBox.center` (L2475) -> V1
- `OrientedBoundBox.is_completely_inside` (L2486) -> V1
- `OrientedBoundBox.is_outside` (L2506) -> V1
- `Rotation.__init__` (L2569) -> V1
- `Matrix.__init__` (L2749) -> V1
- `Matrix.__init__` (L2756) -> V1
- `Matrix.rotate` (L2844) -> V1
- `Matrix.inverse` (L2850) -> V1
- `Matrix.transposed_list` (L2885) -> V1
- `Matrix._copied_trsf` (L2938) -> V1
- `Matrix.__getitem__` (L2950) -> V1
- `Plane.get_topods_face_normal` (L3116) -> S5
- `Plane.__init__` (L3146) -> S2
- `Plane.__init__` (L3185) -> S2
- `Plane.wrapped` (L3345) -> V1
- `Plane._ensure_right_handed` (L3350) -> V1
- `Plane.__copy__` (L3365) -> V1
- `Plane.__deepcopy__` (L3369) -> V1
- `Plane.origin` (L3458) -> V1
- `Plane.origin` (L3463) -> V1
- `Plane.z_dir` (L3468) -> V1
- `Plane.x_dir` (L3473) -> V1
- `Plane.x_dir` (L3478) -> V1
- `Plane.y_dir` (L3485) -> V1
- `Plane.y_dir` (L3490) -> V1
- `Plane.shift_origin` (L3496) -> V1
- `Plane.move` (L3604) -> V1
- `Plane.forward_transform` (L3617) -> V1
- `Plane.reverse_transform` (L3626) -> V1
- `Plane.to_gp_ax3` (L3639) -> V1
- `Plane.to_gp_ax2` (L3643) -> V1
- `Plane._to_from_local_coords` (L3647) -> T1
- `Plane.location_between` (L3732) -> V1
- `Plane.contains` (L3741) -> V1
- `Plane._intersect_axis` (L3764) -> V1
- `Plane._intersect_plane` (L3777) -> V1

`src/build123d/importers.py`

- `import_brep` (L112) -> X4
- `import_step` (L152) -> X2
- `import_stl` (L311) -> X7
- `import_svg` (L443) -> X9

`src/build123d/mesher.py`

- `Mesher.__init__` (L153) -> X14
- `Mesher.triangle_counts` (L167) -> X14
- `Mesher.vertex_counts` (L172) -> X14
- `Mesher.mesh_count` (L177) -> X14
- `Mesher.library_version` (L183) -> X14
- `Mesher.add_meta_data` (L188) -> X14
- `Mesher.get_meta_data` (L233) -> X14
- `Mesher.get_meta_data_by_key` (L247) -> X14
- `Mesher.get_mesh_properties` (L256) -> X14
- `Mesher._mesh_shape` (L271) -> X5
- `Mesher._create_3mf_mesh` (L315) -> X14
- `Mesher._add_color` (L361) -> X14
- `Mesher.add_shape` (L373) -> X6
- `Mesher._get_shape` (L489) -> X7
- `Mesher.read` (L541) -> X14
- `Mesher.write` (L585) -> X14
- `Mesher.write_stream` (L601) -> X14

`src/build123d/objects_curve.py`

- `BaseCurveObject.__init__` (L160) -> V3
- `BaseLineObject.__init__` (L174) -> V3
- `BaseEdgeObject.__init__` (L188) -> V3

`src/build123d/objects_part.py`

- `BasePartObject.__init__` (L74) -> V3

`src/build123d/objects_sketch.py`

- `BaseSketchObject.__init__` (L81) -> V3

`src/build123d/operations_generic.py`

- `bounding_box` (L288) -> V3
- `chamfer` (L354) -> V3
- `fillet` (L515) -> V3
- `mirror` (L660) -> V3
- `offset` (L737) -> V3
- `project_to_plane` (L905) -> V3
- `project` (L1078) -> V3
- `scale` (L1231) -> V3
- `split` (L1294) -> V3
- `sweep` (L1424) -> V3

`src/build123d/operations_part.py`

- `draft` (L66) -> V3
- `loft` (L264) -> V3
- `make_brake_formed` (L395) -> V3
- `project_to_shape` (L574) -> V3
- `revolve` (L726) -> V3
- `section` (L780) -> V3
- `_thicken_sheet` (L847) -> V3
- `thicken` (L876) -> V3

`src/build123d/operations_sheet.py`

- `_outward_direction` (L148) -> V3
- `_current_sheet` (L155) -> V3
- `_apply_faces` (L594) -> V3
- `_bend_beyond` (L1324) -> V3
- `corner_relief` (L2012) -> V3
- `bend_relief` (L2217) -> V3
- `_corner_frames` (L2403) -> V3
- `_replace_relief_faces` (L2607) -> V3
- `_corner_faces` (L2661) -> V3
- `_fold_outward` (L2860) -> V3
- `_bend_end_frames` (L2935) -> V3
- `_wrap_strip` (L3326) -> F2

`src/build123d/operations_sketch.py`

- `make_face` (L199) -> V3
- `make_hull` (L241) -> V3
- `trace` (L289) -> V3

`src/build123d/persistence.py`

- `serialize_shape` (L54) -> X3
- `deserialize_shape` (L64) -> X3
- `serialize_location` (L74) -> V1
- `deserialize_location` (L98) -> V1
- `reduce_shape` (L125) -> X3
- `reduce_location` (L130) -> V1
- `modify_copyreg` (L135) -> X3

`src/build123d/sheet_utils.py`

- `FaceMap.key` (L103) -> V3
- `_uv_topods_edge` (L349) -> M18
- `_make_uv_wire` (L371) -> M18
- `_edges_match` (L405) -> V3
- `_uv_topods_face_with_map` (L419) -> M18
- `_scale_developed_face` (L478) -> M18
- `is_positive_bend` (L507) -> S2
- `_develop_face` (L520) -> M18
- `_ordered_developed_edge_points` (L538) -> V3
- `_move_developed_face` (L554) -> M18
- `_place_adjacent_developed_face` (L571) -> V3
- `_sew_developed_faces` (L627) -> F8
- `_folds_up` (L655) -> S2
- `_unfolded_face` (L689) -> M18
- `_require_tangent` (L752) -> S2
- `_unfold_shell` (L785) -> M18

`src/build123d/text.py`

- `FontManager.__init__` (L82) -> X13
- `FontManager.available_fonts` (L116) -> X13
- `FontManager.check_font` (L137) -> X13
- `FontManager.find_font` (L141) -> X13
- `FontManager.register_font` (L145) -> X13
- `FontManager._get_font_faces` (L233) -> X13

`src/build123d/vtk_tools.py`

- `to_vtk_poly_data` (L124) -> X10
- `to_vtkpoly_string` (L172) -> X10

`src/build123d/topology/composite.py`

- `Compound.__init__` (L139) -> V3
- `Compound._dim` (L182) -> V3
- `Compound.extrude` (L215) -> P2
- `Compound.resolve_font` (L233) -> X13
- `Compound.make_text` (L269) -> X13
- `Compound.__add__` (L499) -> M1
- `Compound.__bool__` (L561) -> V3
- `Compound.__iter__` (L568) -> V3
- `Compound.center` (L608) -> Q20
- `Compound.compounds` (L646) -> V3
- `Compound.do_children_intersect` (L660) -> M1
- `Compound.get_type` (L721) -> V3
- `Compound._global_elements` (L765) -> V4
- `Compound.unwrap` (L948) -> V3
- `Compound._rebuild_from_children` (L983) -> V4
- `Compound._remove` (L1038) -> V3

`src/build123d/topology/constrained_lines.py`

- `_edge_to_qualified_2d` (L137) -> W4
- `_edge_from_circle` (L157) -> W4
- `_param_in_trim` (L171) -> W4
- `_as_gcc_arg` (L182) -> W4
- `_as_gcc_arg` (L188) -> W4
- `_as_gcc_arg` (L193) -> W4
- `_two_arc_edges_from_params` (L216) -> W4
- `_edge_from_line` (L241) -> W4
- `_gp_lin2d_from_axis` (L269) -> W4
- `_enclosed_circ_param_offset` (L298) -> W4
- `_circ_params_on_curves` (L340) -> W4
- `_make_2tan_rad_arcs` (L362) -> W4
- `_make_2tan_on_arcs` (L513) -> W4
- `_make_3tan_arcs` (L620) -> W4
- `_make_tan_cen_arcs` (L726) -> W4
- `_make_tan_on_rad_arcs` (L809) -> W4
- `_make_2tan_lines` (L891) -> W4
- `_make_tan_oriented_lines` (L954) -> W4

`src/build123d/topology/history.py`

- `MakeShapeLike.Generated` (L69) -> H1
- `MakeShapeLike.Modified` (L70) -> H1
- `_answers` (L73) -> H1
- `tracked_subshapes` (L86) -> H1
- `ShapeHistory.__init__` (L117) -> H1
- `ShapeHistory.from_boolean` (L131) -> H1
- `ShapeHistory.from_unify` (L141) -> H1
- `ShapeHistory.from_algorithm` (L146) -> H1
- `ShapeHistory.from_sewing` (L178) -> H1
- `ShapeHistory.from_relocation` (L205) -> H1
- `ShapeHistory.add_modified` (L261) -> H1
- `ShapeHistory.merge` (L271) -> H1
- `ShapeHistory.with_inputs` (L278) -> H1
- `ShapeHistory.is_last` (L293) -> H1
- `ShapeHistory.is_new` (L307) -> H1
- `ShapeHistory.modified` (L315) -> H1
- `ShapeHistory.generated` (L321) -> H1
- `ShapeHistory.is_removed` (L327) -> H1
- `ShapeHistory.trace` (L333) -> H1
- `Trace.__init__` (L346) -> H1
- `Trace.is_untouched` (L359) -> H1
- `Trace.is_modified` (L363) -> H1
- `Trace.is_generated` (L367) -> H1
- `Trace.is_descendant` (L371) -> H1

`src/build123d/topology/kernel.py`

- `list_shapes` (L36) -> V3

`src/build123d/topology/one_d.py`

- `_analyze_wire_fillet_corner` (L286) -> W3
- `_topods_edge_contains_vertex` (L315) -> Q3
- `_split_edge_at_vertex` (L329) -> W5
- `_wire_fillet_corner_is_tangent_continuous` (L347) -> W3
- `_solve_wire_fillet_corner_geom2dgcc_circ2d2tanrad` (L377) -> W3
- `_splice_wire_fillet_corner` (L418) -> W3
- `_offset_curves_to_bsplines` (L484) -> C10
- `_joined_wire` (L528) -> H1
- `_record_matching_vertices` (L555) -> H1
- `_ellipse_through` (L599) -> C1
- `_kernel_shape` (L652) -> V3
- `_extended_to` (L669) -> C8
- `_analytic_subset` (L718) -> Q3
- `Mixin1D.is_closed` (L853) -> V5
- `Mixin1D.is_forward` (L860) -> V3
- `Mixin1D.convexity` (L867) -> Q29
- `Mixin1D.length` (L915) -> Q9
- `Mixin1D.radius` (L922) -> Q8
- `Mixin1D.__add__` (L985) -> W1
- `Mixin1D.center` (L1070) -> Q9
- `Mixin1D.derivative_at` (L1265) -> Q1
- `Mixin1D.end_point` (L1318) -> Q1
- `Mixin1D._intersect` (L1328) -> M2
- `Mixin1D.location_at` (L1392) -> Q7
- `Mixin1D._frame_location` (L1471) -> Q7
- `Mixin1D.locations` (L1503) -> Q7
- `Mixin1D.normal` (L1555) -> Q10
- `Mixin1D.offset_2d` (L1589) -> W2
- `Mixin1D.position_at` (L1814) -> Q1
- `Mixin1D.positions` (L1842) -> Q1
- `Mixin1D._deflection_parameters` (L1871) -> Q6
- `Mixin1D.project` (L1898) -> M11
- `Mixin1D.drawing_view` (L1949) -> X11
- `Mixin1D.start_point` (L2079) -> Q1
- `Edge.__init__` (L2153) -> C1
- `Edge.arc_center` (L2187) -> Q8
- `Edge.extrude` (L2205) -> P2
- `Edge.make_bezier` (L2225) -> C4
- `Edge.make_circle` (L2274) -> C1
- `Edge.make_ellipse` (L2713) -> C1
- `Edge.make_parabola` (L2780) -> C3
- `Edge.make_hyperbola` (L2817) -> C3
- `Edge.make_helix` (L2870) -> C7
- `Edge.make_line` (L2934) -> C1
- `Edge.make_spline` (L2982) -> C5
- `Edge.make_bspline` (L3078) -> C4
- `Edge.make_spline_approx` (L3157) -> C6
- `Edge.make_tangent_arc` (L3210) -> C2
- `Edge.make_three_point_arc` (L3232) -> C1
- `Edge.find_intersection_points` (L3301) -> Q4
- `Edge.geom_adaptor` (L3445) -> Q1
- `Edge.geom_equal` (L3451) -> Q8
- `Edge.is_subset_of` (L3578) -> Q3
- `Edge._occt_param_at` (L3661) -> Q2
- `Edge.param_at_point` (L3790) -> Q3
- `Edge.reversed` (L3972) -> C8
- `Edge.to_analytic` (L3999) -> C10
- `Edge.trim` (L4077) -> C8
- `Edge.trim_to_length` (L4125) -> C8
- `Wire.__init__` (L4237) -> W1
- `Wire.__init__` (L4328) -> W1
- `Wire._make_wire` (L4395) -> W1
- `Wire.combine` (L4511) -> W1
- `Wire.make_polygon` (L4727) -> W1
- `Wire._split_parts` (L4794) -> M3
- `Wire._split_side` (L4799) -> M3
- `Wire.chamfer_2d` (L4809) -> W3
- `Wire.edges` (L4891) -> V5
- `Wire.fillet_2d` (L4922) -> W3
- `Wire.fix_degenerate_edges` (L4994) -> W6
- `Wire.geom_adaptor` (L5015) -> Q1
- `Wire.param_at` (L5113) -> Q3
- `Wire.param_at_point` (L5147) -> Q3
- `Wire._occt_param_at` (L5249) -> Q2
- `Wire.project_to_shape` (L5324) -> M11
- `Wire.stitch` (L5458) -> W1
- `Wire._to_bspline` (L5480) -> C9
- `edges_to_wires` (L5600) -> W1
- `offset_topods_face` (L5627) -> M8
- `topo_explore_connected_edges` (L5636) -> Q30
- `_edge_is_seam_of` (L5711) -> V5
- `_edge_as_bounded_by` (L5722) -> V5
- `_dihedral_convexity` (L5732) -> Q29
- `topo_explore_connected_faces` (L5793) -> V5

`src/build123d/topology/shape_core.py`

- `Shape.__init__` (L320) -> V3
- `Shape.is_empty` (L402) -> V3
- `Shape.area` (L459) -> Q20
- `Shape._made_by` (L528) -> H1
- `Shape._history_here` (L534) -> H1
- `Shape.geom_type` (L576) -> S2
- `Shape.is_manifold` (L602) -> Q26
- `Shape.is_null` (L667) -> V3
- `Shape.is_valid` (L677) -> Q25
- `Shape.location` (L706) -> V4
- `Shape.location` (L712) -> V4
- `Shape.matrix_of_inertia` (L718) -> Q20
- `Shape.principal_properties` (L790) -> Q20
- `Shape.shape_type` (L819) -> V3
- `Shape.static_moments` (L829) -> Q20
- `Shape.register_shape_constructor` (L860) -> V3
- `Shape.cast` (L901) -> V3
- `Shape._build_tree` (L949) -> V3
- `Shape.__copy__` (L1272) -> X3
- `Shape.__deepcopy__` (L1292) -> X3
- `Shape._placed` (L1324) -> V4
- `Shape._transformed` (L1349) -> V4
- `Shape._copied` (L1372) -> X3
- `Shape._copied_node` (L1421) -> X3
- `Shape.__getstate__` (L1462) -> V3
- `Shape.__hash__` (L1512) -> V3
- `Shape.compute_volume` (L1559) -> Q20
- `Shape.clean` (L1636) -> M14
- `Shape.cut` (L1711) -> M1
- `Shape.distance` (L1725) -> Q23
- `Shape.distance_to_with_closest_points` (L1743) -> Q23
- `Shape.distances` (L1768) -> Q23
- `Shape.edges` (L1795) -> V5
- `Shape._select` (L1811) -> V5
- `Shape.entities` (L1837) -> V5
- `Shape.faces_intersected_by_axis` (L1851) -> Q28
- `Shape.fix` (L1895) -> M15
- `Shape.fuse` (L1907) -> M1
- `Shape.get_top_level_shapes` (L1958) -> V5
- `Shape.is_equal` (L2071) -> V3
- `Shape.is_same` (L2086) -> V3
- `Shape.locate` (L2101) -> V4
- `Shape.located` (L2115) -> V4
- `Shape.mesh` (L2133) -> X5
- `Shape.mirror` (L2151) -> T1
- `Shape.move` (L2173) -> V4
- `Shape.moved` (L2187) -> V4
- `Shape.oriented_bounding_box` (L2204) -> Q22
- `Shape.project_faces` (L2214) -> M11
- `Shape.radius_of_gyration` (L2333) -> Q20
- `Shape.rotate` (L2366) -> T1
- `Shape.scale` (L2392) -> T1
- `Shape.show_topology` (L2461) -> V5
- `Shape.split` (L2558) -> M3
- `Shape._split_parts` (L2733) -> M3
- `Shape._split_side` (L2739) -> M3
- `Shape._pieces` (L2744) -> M3
- `Shape.tessellate` (L2761) -> X5
- `Shape.tessellate_with_uvs` (L2812) -> X5
- `Shape.to_splines` (L3031) -> M16
- `Shape.transform_geometry` (L3068) -> T1
- `Shape.transform_shape` (L3104) -> T1
- `Shape.transformed` (L3125) -> T1
- `Shape.translate` (L3154) -> T1
- `Shape._apply_transform` (L3185) -> T1
- `Shape._bool_op` (L3226) -> M1
- `Shape._bool_op_list` (L3346) -> M1
- `Shape._ocp_section` (L3376) -> M4
- `find_same_topods` (L3561) -> V3
- `relocation_between` (L3591) -> V4
- `topo_distance_to` (L3602) -> V5
- `ShapeList.expand` (L3924) -> V3
- `ShapeList.filter_by` (L3991) -> S2
- `ShapeList._group_by` (L4267) -> V3
- `ShapeList._sort_by` (L4408) -> V3
- `Joint._transformed_location` (L4625) -> V1
- `Joint._transformed_direction` (L4639) -> V1
- `Joint._transform` (L4649) -> V1
- `_faces_of` (L4901) -> V5
- `_topods_area` (L4919) -> Q20
- `_sew_topods_faces` (L4926) -> F8
- `_topods_bool_op` (L4943) -> M1
- `_topods_entities` (L4982) -> V5
- `_topods_face_normal_at` (L4996) -> S5
- `downcast` (L5011) -> V3
- `fix` (L5027) -> M15
- `get_top_level_topods_shapes` (L5043) -> V5
- `shapetype` (L5089) -> V3
- `topods_dim` (L5097) -> V3
- `unwrap_topods_compound` (L5117) -> V5
- `_empty_compound_at` (L5144) -> V3
- `_make_topods_compound_from_shapes` (L5152) -> V3

`src/build123d/topology/silhouette.py`

- `_as_face` (L95) -> V3
- `Viewer.contour` (L138) -> X12
- `contour_edges` (L146) -> X12
- `_walking_points` (L186) -> X12
- `_analytic_edges` (L198) -> X12
- `_normal_turns_through` (L267) -> X12
- `_degenerate_edges` (L317) -> V5
- `split_by_silhouette` (L330) -> X12
- `_project_profile_by_extrusion` (L420) -> M1
- `_as_one_shape` (L506) -> V3
- `_shadows` (L511) -> P2
- `silhouette_on_plane` (L586) -> F1
- `curve_shadow` (L657) -> M12

`src/build123d/topology/three_d.py`

- `Mixin3D._make_3d_result` (L243) -> V3
- `Mixin3D.center` (L260) -> Q20
- `Mixin3D.chamfer` (L288) -> M6
- `Mixin3D.dprism` (L362) -> P8
- `Mixin3D.fillet` (L418) -> M5
- `Mixin3D.hollow` (L463) -> M7
- `Mixin3D._intersect` (L539) -> M1
- `Mixin3D.is_inside` (L619) -> Q24
- `Mixin3D.max_fillet` (L638) -> M5
- `Mixin3D.offset_3d` (L716) -> M7
- `_fillet_failure_details` (L844) -> M5
- `_check_sweep_profile` (L888) -> V5
- `_forward_solid` (L911) -> P7
- `Solid.__init__` (L958) -> V3
- `Solid.touch` (L1010) -> Q27
- `Solid._make_solid` (L1222) -> P7
- `Solid._set_sweep_mode` (L1232) -> P5
- `Solid.extrude` (L1252) -> P2
- `Solid.extrude_linear_with_rotation` (L1270) -> P6
- `Solid.extrude_taper` (L1366) -> P2
- `Solid._extrusion_until_next` (L1594) -> P2
- `Solid._became` (L1714) -> V3
- `Solid.make_box` (L1737) -> P1
- `Solid.make_cone` (L1765) -> P1
- `Solid.make_cylinder` (L1800) -> P1
- `Solid.loft` (L1832) -> P4
- `Solid.make_sphere` (L1862) -> P1
- `Solid.make_torus` (L1897) -> P1
- `Solid.make_wedge` (L1934) -> P1
- `Solid.revolve` (L1976) -> P3
- `Solid.sweep` (L2013) -> P5
- `Solid.sweep_multi` (L2108) -> P5
- `Solid.thicken` (L2181) -> M9
- `Solid.draft` (L2245) -> M10

`src/build123d/topology/two_d.py`

- `Mixin2D.__add__` (L240) -> F8
- `Mixin2D.__neg__` (L317) -> F9
- `Mixin2D.split_by_perimeter` (L351) -> M13
- `Mixin2D.find_intersection_points` (L484) -> Q28
- `Mixin2D._intersect` (L532) -> M2
- `Mixin2D.touch` (L634) -> Q27
- `Mixin2D.offset` (L741) -> M8
- `Face.__init__` (L865) -> F1
- `Face.__init__` (L915) -> F1
- `Face.axis_of_rotation` (L1006) -> S2
- `Face.extrusion_direction` (L1041) -> S2
- `Face.convexity` (L1232) -> S3
- `Face.is_planar` (L1311) -> S2
- `Face.radii` (L1347) -> S2
- `Face.radius` (L1358) -> S2
- `Face.seams` (L1374) -> V5
- `Face.semi_angle` (L1380) -> S2
- `Face._uv_edge` (L1390) -> M18
- `Face.uv_face_with_map` (L1395) -> M18
- `Face.extrude` (L1481) -> P2
- `Face.make_bezier_surface` (L1501) -> F5
- `Face.make_gordon_surface` (L1550) -> F7
- `Face.make_rect` (L1635) -> F1
- `Face._build_surface_face` (L1677) -> F4
- `Face._add_surface_holes` (L1691) -> F2
- `Face.make_surface` (L1708) -> F4
- `Face.make_surface_from_array_of_points` (L1800) -> F6
- `Face.make_surface_from_curves` (L1874) -> F3
- `Face.make_surface_patch` (L1916) -> F4
- `Face.revolve` (L2000) -> P3
- `Face.sew_faces` (L2028) -> F8
- `Face.sweep` (L2068) -> P5
- `Face.center` (L2116) -> S7
- `Face.chamfer_2d` (L2142) -> W3
- `Face.derivative_at` (L2199) -> S1
- `Face.fillet_2d` (L2250) -> W3
- `Face.geom_adaptor` (L2292) -> S1
- `Face.is_coplanar` (L2365) -> S2
- `Face.is_inside` (L2448) -> S4
- `Face.location_at` (L2487) -> S1
- `Face.make_holes` (L2579) -> F2
- `Face.normal_at` (L2652) -> S5
- `Face.outer_wire` (L2772) -> V5
- `Face.param_at_point` (L2779) -> S1
- `Face.position_at` (L2833) -> S1
- `Face.without_holes` (L2905) -> F2
- `Face._uv_bounds` (L3140) -> S6
- `Shell.__init__` (L3160) -> V3
- `Shell.volume` (L3209) -> Q20
- `Shell._split_parts` (L3226) -> M3
- `Shell._split_side` (L3231) -> M3
- `Shell._sewn_sheet` (L3400) -> F8
- `Shell.extrude` (L3455) -> P2
- `Shell.loft` (L3473) -> P4
- `Shell.revolve` (L3503) -> P3
- `Shell.sweep` (L3529) -> P5
- `Shell.unfold` (L3576) -> M18
- `Shell.center` (L3621) -> Q20

`src/build123d/topology/utils.py`

- `_topods_face_position` (L104) -> S1
- `_topods_face_normal` (L114) -> S1
- `_topods_face_center` (L125) -> S7
- `_topods_point_on_face` (L132) -> Q24
- `_make_topods_shell` (L142) -> F8
- `_topods_material_side` (L171) -> Q29
- `_extrude_topods_shape` (L202) -> P2
- `_make_loft` (L243) -> P4
- `_make_topods_face_from_wires` (L309) -> F1
- `_make_topods_face_on_surface` (L369) -> F2
- `delta` (L404) -> V3
- `find_max_dimension` (L419) -> Q21
- `new_edges` (L445) -> M1
- `unwrapped_shapetype` (L503) -> V3

`src/build123d/topology/uv_offset.py`

- `_by_surface` (L225) -> M17
- `_carrier` (L313) -> M17
- `_offset_cone` (L439) -> M17
- `_flattened` (L611) -> M17
- `_Chart.derivatives` (L723) -> S1
- `_offset_geodesic` (L769) -> M17
- `_prove` (L897) -> V3
- `_mended` (L984) -> M17
- `_closed_up` (L1009) -> C4
- `_boundary` (L1089) -> V5
- `_within_the_surface` (L1113) -> S6
- `_margin` (L1166) -> S8
- `_outwards` (L1205) -> S8
- `_beside_edge` (L1230) -> S8
- `_kernel_try` (L1639) -> W2
- `_region` (L1672) -> F1

`src/build123d/topology/uv_write.py`

- `_VertexPool.__init__` (L176) -> F2
- `_VertexPool.at` (L179) -> F2
- `_VertexPool.cover` (L189) -> F2
- `_as_face` (L197) -> V3
- `UVFrame.__init__` (L227) -> F2
- `UVFrame.punch` (L396) -> F2
- `UVFrame._lift_edge` (L435) -> F2
- `UVFrame._lift_wire` (L496) -> F2
- `UVFrame._lift_face` (L506) -> F2
- `UVFrame._point` (L515) -> S1
- `UVFrame._trimmed_to` (L584) -> F2
- `UVFrame._write_around` (L683) -> F2
- `UVFrame._seam_edges` (L846) -> F2
- `UVFrame._write_loop` (L929) -> F2
- `UVFrame._write_edge` (L969) -> F2
- `UVFrame._write_wire` (L1052) -> F2
- `UVFrame._oriented` (L1095) -> F2
- `UVFrame._write_face` (L1105) -> F2
- `_is_clockwise` (L1129) -> S4
- `_outline_runs` (L1141) -> F2
- `_surface_periods` (L1246) -> S6
- `_meets_itself` (L1291) -> C8
- `_halves` (L1298) -> C8
- `_affine_image` (L1320) -> C4
- `_conic_image` (L1362) -> C4
- `_cone_sector` (L1488) -> S2
- `_sphere_map` (L1558) -> S2

`src/build123d/topology/zero_d.py`

- `Vertex.__init__` (L109) -> V3
- `Vertex.__init__` (L120) -> V3
- `Vertex._owning_face` (L204) -> V5
- `Vertex._only_face` (L211) -> V5
- `Vertex._face_tangents` (L243) -> S8
- `Vertex._corner_convexity` (L277) -> Q29
- `Vertex._crease_convexity` (L303) -> Q29
- `Vertex._point` (L337) -> V3
- `topo_explore_common_vertex` (L526) -> V5
