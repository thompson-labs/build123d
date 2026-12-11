# SPDX-License-Identifier: Apache-2.0
"""Type stubs for the native module of solidcore_py."""

from collections.abc import Sequence
from typing import Any, Literal, final

Vec3 = tuple[float, float, float]
Point = tuple[float, float, float]
# A placement: 4x4, row-major, acting on column vectors: p' = M @ (x, y, z, 1).
Matrix = Sequence[Sequence[float]]
BoundingBox = tuple[tuple[float, float, float], tuple[float, float, float]]

SOLIDCORE_REVISION: str
__version__: str

@final
class Body:
    """An immutable solid or sheet held by the kernel, with a lazy placement.

    Compares and hashes by identity. Every operation copies its operands, so a Body never
    changes. Moving a body is O(1): the placement is applied when first needed and cached.
    """

    @property
    def kind(self) -> Literal["solid", "sheet", "wire", "empty"]: ...
    @property
    def placement(self) -> list[list[float]] | None: ...
    @property
    def is_resolved(self) -> bool: ...
    def moved(self, matrix: Matrix) -> Body: ...
    def resolve(self) -> Body: ...
    def shares_kernel_body(self, other: Body) -> bool: ...
    @property
    def kernel_id(self) -> int:
        """A number naming the kernel body this body places: the same for a body and its
        moved copies, different for live bodies that share no kernel body."""
        ...
    def faces(self) -> tuple[Face, ...]: ...
    def edges(self) -> tuple[Edge, ...]: ...
    def vertices(self) -> tuple[Vertex, ...]: ...
    def shells(self) -> tuple[Shell, ...]: ...
    def counts(self) -> tuple[int, int, int]: ...
    def solid_count(self) -> int: ...
    def volume(self, accuracy: float = 1e-6) -> float: ...
    def area(self, accuracy: float = 1e-6) -> float: ...
    def center_of_mass(self, accuracy: float = 1e-6) -> Point: ...
    def mass_properties(self, accuracy: float = 1e-6) -> dict[str, Any]: ...
    def bounding_box(self, tight: bool = True) -> BoundingBox: ...
    def tolerance(self) -> float: ...
    def classify_point(self, point: Vec3) -> Literal["inside", "outside", "on"]: ...
    def closest_point(self, point: Vec3) -> tuple[Point, float]: ...
    def distance_to(self, other: Body) -> tuple[float, Point, Point]: ...
    def check(self, level: Literal["basic", "geometry", "all"] = "geometry") -> CheckReport: ...
    def to_smb(self, ascii: bool = False) -> bytes: ...
    @classmethod
    def from_smb(cls, data: bytes, ascii: bool = False) -> Body: ...
    def to_record_json(self) -> str: ...
    @classmethod
    def from_record_json(cls, text: str, trusted: bool = False) -> Body: ...
    def __reduce__(self) -> tuple[Any, tuple[bytes]]: ...

@final
class CheckReport:
    """What the kernel's validity check found."""

    valid: bool
    failures: int
    failed_tests: list[int]
    text: str
    level: str
    def __bool__(self) -> bool: ...

@final
class Face:
    """A face of a body: (body, record index). Hashable; equal when body and index are."""

    @property
    def body(self) -> Body: ...
    @property
    def index(self) -> int: ...
    @property
    def is_forward(self) -> bool: ...
    def edges(self) -> tuple[Edge, ...]: ...
    def loops(self) -> tuple[tuple[Edge, ...], ...]: ...
    def vertices(self) -> tuple[Vertex, ...]: ...
    def adjacent_faces(self) -> tuple[Face, ...]: ...
    def shell(self) -> Shell | None: ...
    def area(self, accuracy: float = 1e-6) -> float: ...
    def center(self, accuracy: float = 1e-6) -> Point: ...
    def uv_bounds(self) -> tuple[tuple[float, float], tuple[float, float]]: ...
    def point_at(self, u: float, v: float) -> Point: ...
    def normal_at(self, u: float, v: float) -> Vec3: ...
    def normal_at_point(self, point: Vec3) -> Vec3 | None: ...
    def closest_point(self, point: Vec3) -> tuple[Point, tuple[float, float], float]: ...
    def project_point(self, point: Vec3, tolerance: float = 1e-6) -> Point | None: ...
    def surface_type(self, tolerance: float = 1e-6) -> SurfaceType: ...
    def to_sheet(self) -> Body: ...
    def bounding_box(self) -> BoundingBox: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...

@final
class Edge:
    """An edge of a body: (body, record index). Hashable; equal when body and index are."""

    @property
    def body(self) -> Body: ...
    @property
    def index(self) -> int: ...
    @property
    def is_closed(self) -> bool: ...
    @property
    def interval(self) -> tuple[float, float]: ...
    def faces(self) -> tuple[Face, ...]: ...
    def vertices(self) -> tuple[Vertex, ...]: ...
    def length(self, accuracy: float = 1e-9) -> float: ...
    def point_at(self, t: float) -> Point: ...
    def tangent_at(self, t: float) -> Vec3: ...
    def derivative_at(self, t: float) -> Vec3: ...
    def closest_point(self, point: Vec3) -> tuple[Point, float, float]: ...
    def curve_type(self, tolerance: float = 1e-6) -> CurveType: ...
    def to_curve(self) -> Curve: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...

@final
class Vertex:
    """A vertex of a body: (body, record index). Hashable; equal when body and index are."""

    @property
    def body(self) -> Body: ...
    @property
    def index(self) -> int: ...
    @property
    def point(self) -> Point: ...
    def edges(self) -> tuple[Edge, ...]: ...
    def faces(self) -> tuple[Face, ...]: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...

@final
class Shell:
    """A shell of a body: (body, record index)."""

    @property
    def body(self) -> Body: ...
    @property
    def index(self) -> int: ...
    @property
    def is_closed(self) -> bool: ...
    def faces(self) -> tuple[Face, ...]: ...
    def __eq__(self, other: object) -> bool: ...
    def __hash__(self) -> int: ...

@final
class Curve:
    """A free curve: the kernel's record curve over a parameter interval."""

    @staticmethod
    def line(start: Vec3, end: Vec3) -> Curve: ...
    @staticmethod
    def circle(center: Vec3, normal: Vec3, x_dir: Vec3, radius: float) -> Curve: ...
    @property
    def interval(self) -> tuple[float, float]: ...
    @property
    def start_point(self) -> Point: ...
    @property
    def end_point(self) -> Point: ...
    def point_at(self, t: float) -> Point: ...
    def tangent_at(self, t: float) -> Vec3: ...
    def derivative_at(self, t: float) -> Vec3: ...
    def curvature_at(self, t: float) -> Vec3: ...
    def position_at(self, fraction: float) -> Point: ...
    def length(self) -> float: ...
    def point_at_length(self, distance: float, from_end: bool = False) -> tuple[Point, float]: ...
    def closest_point(self, point: Vec3, tolerance: float = 1e-9) -> tuple[Point, float, float]: ...
    def moved(self, matrix: Matrix) -> Curve: ...
    def curve_type(self, tolerance: float = 1e-6) -> CurveType: ...
    def to_record_json(self) -> str: ...
    @classmethod
    def from_record_json(cls, text: str) -> Curve: ...
    # ---- curves, wires and planar profiles ----
    # constructors
    @staticmethod
    def arc_about(center: Vec3, normal: Vec3, start: Vec3, end: Vec3) -> Curve: ...
    @staticmethod
    def circle_through(a: Vec3, b: Vec3, c: Vec3) -> Curve: ...
    @staticmethod
    def arc_through(a: Vec3, b: Vec3, c: Vec3) -> Curve: ...
    @staticmethod
    def tangent_arc(start: Vec3, tangent: Vec3, end: Vec3) -> Curve: ...
    @staticmethod
    def ellipse(
        center: Vec3, x_dir: Vec3, y_dir: Vec3, major_radius: float, minor_radius: float
    ) -> Curve: ...
    @staticmethod
    def bspline(
        poles: Sequence[Vec3], knots: Sequence[float], weights: Sequence[float] | None = None
    ) -> Curve: ...
    @staticmethod
    def bezier(poles: Sequence[Vec3], weights: Sequence[float] | None = None) -> Curve: ...
    @staticmethod
    def cv_curve(points: Sequence[Vec3], degree: int = 3) -> Curve: ...
    @staticmethod
    def interpolate(
        points: Sequence[Vec3],
        degree: int = 3,
        start_tangent: Vec3 | None = None,
        end_tangent: Vec3 | None = None,
    ) -> tuple[Curve, float]: ...
    @staticmethod
    def approximate(points: Sequence[Vec3], tolerance: float, degree: int = 3) -> tuple[Curve, float]: ...
    @staticmethod
    def helix(
        height: float,
        radius: float,
        turns: float,
        end_radius: float | None = None,
        right_handed: bool = True,
        tolerance: float = 1e-6,
        placement: Matrix | None = None,
    ) -> Curve: ...
    @staticmethod
    def parabola(
        center: Vec3, x_dir: Vec3, y_dir: Vec3, focal_length: float, t0: float, t1: float
    ) -> Curve: ...
    @staticmethod
    def hyperbola(
        center: Vec3,
        x_dir: Vec3,
        y_dir: Vec3,
        major_radius: float,
        minor_radius: float,
        t0: float,
        t1: float,
    ) -> Curve: ...
    @staticmethod
    def polyline(points: Sequence[Vec3]) -> Curve: ...
    # edits (each a new curve; trimmed, split_at and reversed keep the record)
    def trimmed(self, t0: float, t1: float) -> Curve: ...
    def split_at(self, t: float) -> tuple[Curve, Curve]: ...
    def reversed(self) -> Curve: ...
    def to_nurbs(self) -> Curve: ...
    def extended(
        self,
        length: float,
        at: Literal["start", "end", "both"] = "end",
        how: Literal["linear", "natural"] = "linear",
    ) -> Curve: ...
    def joined(self, other: Curve, tolerance: float = 1e-6) -> Curve: ...
    def offset_planar(
        self, distance: float, side: Literal["left", "right"] = "left", tolerance: float = 1e-6
    ) -> tuple[list[Curve], Vec3, float]: ...
    # queries
    def is_closed(self, tolerance: float = 1e-6) -> bool: ...
    def bounding_box(self) -> BoundingBox: ...
    def plane(self) -> tuple[Point, Vec3] | None: ...
    def samples_at_fractions(
        self, fractions: Sequence[float]
    ) -> tuple[float, list[tuple[Point, Vec3 | None, float]]]: ...
    def deviation(self, other: Curve, samples: int = 33) -> tuple[float, Point, Point, float | None]: ...
    def intersections(
        self, other: Curve, tolerance: float = 1e-7, along: Vec3 | None = None
    ) -> list[tuple[float, float, Point]]: ...
    def plane_intersections(
        self, origin: Vec3, x_dir: Vec3, y_dir: Vec3
    ) -> tuple[bool, list[tuple[float, float]], list[tuple[float, float]]]: ...
    def project_to_face(
        self, body: Body, face: int, direction: Vec3 | None = None, tolerance: float = 1e-6
    ) -> list[Curve]: ...

SurfaceKind = Literal[
    "plane", "cylinder", "cone", "sphere", "torus", "bspline", "revolution", "blend", "sweep", "other"
]
CurveKind = Literal["line", "circle", "ellipse", "bspline", "polyline", "intersection", "other"]
Source = Literal["label", "definition", "recognised", "storage"]

@final
class SurfaceType:
    """What a face's surface is, recognised by the kernel (see the field docs in the module)."""

    kind: SurfaceKind
    source: Source
    exact: bool
    stored: str
    origin: tuple[float, float, float] | None
    axis: tuple[float, float, float] | None
    x_axis: tuple[float, float, float] | None
    radius: float | None
    minor_radius: float | None
    half_angle: float | None
    apex: tuple[float, float, float] | None
    recognition_error: str | None

@final
class CurveType:
    """What an edge's curve is, recognised by the kernel."""

    kind: CurveKind
    source: Source
    exact: bool
    stored: str
    origin: tuple[float, float, float] | None
    direction: tuple[float, float, float] | None
    axis: tuple[float, float, float] | None
    x_axis: tuple[float, float, float] | None
    radius: float | None
    minor_radius: float | None
    recognition_error: str | None

@final
class Mesh:
    """A triangle mesh of a body, grouped by face, with a polyline per edge."""

    positions: list[tuple[float, float, float]]
    normals: list[tuple[float, float, float]]
    triangles: list[tuple[int, int, int]]
    triangle_faces: list[int]
    edges: list[list[tuple[float, float, float]]]
    edge_faces: list[list[int]]
    tolerance: float
    angular_tolerance: float | None
    def buffers(self) -> tuple[bytes, bytes, bytes, bytes]: ...

def make_box(length: float, width: float, height: float, *, placement: Matrix | None = None) -> Body: ...
def make_cylinder(radius: float, height: float, *, placement: Matrix | None = None) -> Body: ...
def make_cone(
    base_radius: float, top_radius: float, height: float, *, placement: Matrix | None = None
) -> Body: ...
def make_sphere(radius: float, *, placement: Matrix | None = None) -> Body: ...
def make_torus(major_radius: float, minor_radius: float, *, placement: Matrix | None = None) -> Body: ...
def make_wedge(
    dx: float,
    dy: float,
    dz: float,
    top_x: tuple[float, float],
    top_z: tuple[float, float],
    *,
    placement: Matrix | None = None,
) -> Body: ...
def fuse(body: Body, *others: Body) -> Body: ...
def cut(body: Body, *tools: Body) -> Body | None: ...
def intersect(body: Body, *others: Body) -> Body | None: ...
def fillet(body: Body, edges: Sequence[Edge], radius: float) -> Body: ...
def chamfer(body: Body, edges: Sequence[Edge], distance: float) -> Body: ...
def shell(body: Body, open_faces: Sequence[Face], thickness: float) -> Body: ...
def extrude(
    profile: Sequence[Curve],
    direction: Vec3,
    distance: float,
    *,
    taper: float = 0.0,
    corner: Literal["curvature", "tangent", "round"] = "curvature",
    cap: bool = True,
    both: bool = False,
) -> Body: ...
def planar_face(loops: Sequence[Curve]) -> Body: ...
def tessellate(
    body: Body, tolerance: float | None = None, angular_tolerance: float | None = None
) -> Mesh: ...
def export_step(
    named: Sequence[tuple[str, Body]], *, file_name: str = "model.step", system: str = "solidcore_py"
) -> str: ...
def import_step(text: str) -> list[tuple[str, Body]]: ...

# ---------------------------------------------------------------------------------------------
# Files and exchange

# Red, green, blue and opacity, each from 0 to 1.
Color = tuple[float, float, float, float]
ColorLike = tuple[float, float, float] | tuple[float, float, float, float]

@final
class StepBody:
    """A body of a STEP product with its name, colour, face colours and presentation layer."""

    def __init__(
        self,
        body: Body,
        name: str = "",
        color: ColorLike | None = None,
        face_colors: dict[int, ColorLike] | None = None,
        layer: str = "",
    ) -> None: ...
    @property
    def body(self) -> Body: ...
    @property
    def name(self) -> str: ...
    @property
    def color(self) -> Color | None: ...
    @property
    def face_colors(self) -> dict[int, Color]: ...
    @property
    def layer(self) -> str: ...
    @property
    def notes(self) -> list[str]: ...

@final
class StepNode:
    """A STEP product: its own bodies and its placed children.

    A node used as a child more than once is one product with several occurrences.
    """

    def __init__(
        self,
        name: str = "",
        bodies: Sequence[Body | StepBody] | None = None,
        children: Sequence[StepNode | tuple[StepNode, Matrix | None, str] | tuple[StepNode, Matrix | None]]
        | None = None,
        color: ColorLike | None = None,
    ) -> None: ...
    @property
    def name(self) -> str: ...
    @property
    def bodies(self) -> list[StepBody]: ...
    @property
    def children(self) -> list[tuple[StepNode, list[list[float]] | None, str]]: ...
    @property
    def color(self) -> Color | None: ...

def export_step_assembly(
    root: StepNode,
    *,
    file_name: str = "model.step",
    author: str = "",
    organization: str = "",
    description: str = "",
    time_stamp: str = "",
    system: str = "solidcore_py",
) -> str: ...
def import_step_assembly(text: str) -> list[StepNode]: ...

@final
class MeshBuffers:
    """A mesh as flat little-endian buffers, for ``numpy.frombuffer``.

    Positions, normals and parameters are float64; indices are uint32.
    """

    @property
    def positions(self) -> bytes: ...  # float64, n x 3
    @property
    def normals(self) -> bytes | None: ...  # float64, n x 3; None when welded
    @property
    def uvs(self) -> bytes | None: ...  # float64, n x 2; None unless asked for
    @property
    def triangles(self) -> bytes: ...  # uint32, m x 3, anticlockwise seen from outside
    @property
    def triangle_faces(self) -> bytes: ...  # uint32, m: the face index of each triangle
    @property
    def edge_points(self) -> bytes: ...  # float64, k x 3: every edge polyline, one after another
    @property
    def edge_offsets(self) -> bytes: ...  # uint32, e + 1: where each edge's points start
    @property
    def edge_vertices(self) -> bytes | None: ...  # uint32, k: vertex of each edge point, welded only
    @property
    def edge_faces(self) -> list[list[int]]: ...
    @property
    def welded(self) -> bool: ...
    @property
    def tolerance(self) -> float: ...
    @property
    def angular_tolerance(self) -> float | None: ...
    @property
    def vertex_count(self) -> int: ...
    @property
    def triangle_count(self) -> int: ...

def mesh(
    body: Body,
    tolerance: float | None = None,
    angular_tolerance: float | None = None,
    *,
    method: Literal["display", "mesh"] = "display",
    max_edge_length: float | None = None,
    min_angle: float | None = None,
    welded: bool = False,
    uvs: bool = False,
) -> MeshBuffers: ...
def mesh_many(
    bodies: Sequence[Body],
    tolerance: float | None = None,
    angular_tolerance: float | None = None,
    *,
    method: Literal["display", "mesh"] = "display",
    max_edge_length: float | None = None,
    min_angle: float | None = None,
    welded: bool = False,
    uvs: bool = False,
) -> list[MeshBuffers]: ...
def body_from_mesh(
    positions: bytes, triangles: bytes, tolerance: float = 1e-3
) -> tuple[Body, Literal["analytic", "faceted"]]: ...

# A planar segment on a drawing's screen (mm, radians):
#   ("line", a, b)
#   ("arc", centre, radius, start, sweep)        anticlockwise for a positive sweep
#   ("cubic", p0, p1, p2, p3)
#   ("conic", a, apex, b, weight)                rational quadratic Bezier, end weights 1
#   ("bezier", [p0, ..., pn])
Point2 = tuple[float, float]
Segment = tuple[Any, ...]
# ("analytic", 0.0), ("bounded", max deviation mm) or ("sampled", max deviation at samples mm)
Accuracy = tuple[Literal["analytic", "bounded", "sampled"], float]

@final
class DrawnPiece:
    """A stretch of a drawn line of one visibility."""

    t: tuple[float, float]
    visibility: Literal["visible", "hidden", "uncertain"]
    covered: bool
    segments: list[Segment]
    accuracy: Accuracy

@final
class DrawnLine:
    """An edge or a silhouette of one body of a drawing, in pieces."""

    body: int
    source: Literal["edge", "silhouette"]
    edge: int | None
    tangent: bool
    face: int | None
    pieces: list[DrawnPiece]

@final
class HiddenLines:
    """An orthographic hidden-line drawing; screen point = (p . x_axis, p . y_axis)."""

    x_axis: Vec3
    y_axis: Vec3
    direction: Vec3
    lines: list[DrawnLine]
    unsupported: list[tuple[int, int, str]]
    stats: dict[str, int]

@final
class Silhouette:
    """One curved face's silhouette on screen."""

    face: int
    segments: list[Segment]
    accuracy: Accuracy
    points: list[Point2]
    curve: Curve | None

def hidden_lines(
    bodies: Sequence[Body],
    direction: Vec3,
    up: Vec3 = (0.0, 0.0, 1.0),
    *,
    tangent_edges: bool = True,
    freeform: bool = False,
    threads: int = 0,
) -> HiddenLines: ...
def silhouettes(
    body: Body, direction: Vec3, up: Vec3 = (0.0, 0.0, 1.0), *, freeform: bool = False
) -> list[Silhouette]: ...

# A DXF entity:
#   ("line", a, b)
#   ("circle", centre, radius)
#   ("arc", centre, radius, start degrees, end degrees)    anticlockwise
#   ("ellipse", centre, major axis, ratio, start, end)
#   ("spline", degree, knots, control points, weights or None)
#   ("polyline", [(x, y, bulge), ...], closed)
DxfEntity = tuple[Any, ...]

def dxf_entities(
    segments: Sequence[Segment],
    *,
    closed: bool = False,
    style: Literal["exact", "polyline"] = "exact",
) -> list[DxfEntity]: ...

# Pickling: a Body pickles as its shared kernel body's .smb bytes and its pending placement;
# a Curve as the compact bytes below.
def curve_to_bytes(curve: Curve) -> bytes: ...
def curve_from_bytes(data: bytes) -> Curve: ...
def _restore_body(data: bytes, placement: Matrix | None = None) -> Body: ...

# ---- Curves, wires and planar profiles ------------------------------------------------------
# Curve's constructors, edits and queries for curves and wires are in its class above, under
# the same heading.

@final
class Wire:
    """An ordered chain of free curves, each starting where the one before ends."""

    def __new__(cls, curves: Sequence[Curve], tolerance: float = 1e-6, sequence: bool = False) -> Wire: ...
    @staticmethod
    def chains(curves: Sequence[Curve], tolerance: float = 1e-6) -> list[Wire]: ...
    @staticmethod
    def polygon(points: Sequence[Vec3], close: bool = True) -> Wire: ...
    @property
    def curves(self) -> list[Curve]: ...
    @property
    def is_closed(self) -> bool: ...
    @property
    def tolerance(self) -> float: ...
    @property
    def start_point(self) -> Point: ...
    @property
    def end_point(self) -> Point: ...
    def __len__(self) -> int: ...
    def vertices(self) -> list[Point]: ...
    def reversed(self) -> Wire: ...
    def lengths(self) -> list[float]: ...
    def length(self) -> float: ...
    def point_at_length(self, distance: float) -> tuple[Point, Vec3 | None, int, float]: ...
    def position_at(self, fraction: float) -> Point: ...
    def tangent_at(self, fraction: float) -> Vec3: ...
    def closest_point(self, point: Vec3) -> tuple[Point, int, float, float]: ...
    def bounding_box(self) -> BoundingBox: ...
    def plane(self) -> tuple[Point, Vec3] | None: ...
    def intersections(self, curve: Curve, tolerance: float = 1e-7) -> list[tuple[int, float, float, Point]]: ...
    def to_curve(self) -> Curve: ...
    def offset_2d(
        self,
        distance: float,
        side: Literal["left", "right", "both", "outside", "inside"] = "left",
        corner: Literal["arc", "intersection", "chamfer"] = "arc",
        normal: Vec3 | None = None,
        tolerance: float = 1e-6,
    ) -> list[Wire]: ...
    def fillet_2d(
        self, radius: float, vertices: Sequence[int], normal: Vec3 | None = None, tolerance: float = 1e-7
    ) -> Wire: ...
    def chamfer_2d(self, distance: float, vertices: Sequence[int], distance2: float | None = None) -> Wire: ...

def make_face(outer: Wire, holes: Sequence[Wire] = ...) -> Body: ...
def face_on_surface(body: Body, face: int, outer: Wire, holes: Sequence[Wire] = ...) -> Body: ...
def boolean2d(a: Body, b: Body, op: Literal["fuse", "cut", "intersect"]) -> Body | None: ...
def ruled_surface(a: Curve, b: Curve, reversed: bool = False) -> Body: ...
def boundary_surface(curves: Sequence[Curve]) -> Body: ...
def gordon_surface(us: Sequence[Curve], vs: Sequence[Curve]) -> tuple[Body, float]: ...
def offset_profile(
    loops: Sequence[Wire],
    distance: float,
    side: Literal["left", "right", "both"] = "left",
    round: bool = True,
) -> Body: ...
def plane_of(curves: Sequence[Curve]) -> tuple[Point, Vec3] | None: ...
def tangent_circles(
    a: Curve | Vec3,
    b: Curve | Vec3,
    radius: float,
    normal: Vec3 | None = None,
    tolerance: float = 1e-7,
) -> tuple[
    Vec3,
    list[
        tuple[
            Point,
            tuple[Point, float | None, Literal["left", "right", "point"]],
            tuple[Point, float | None, Literal["left", "right", "point"]],
        ]
    ],
]: ...

# --- Solid modelling: solids from profiles, booleans with options, blends, history, repair ---
# Angles are radians. A profile or section is a sequence of curves end to end (closed loops,
# the outer loop and its holes together). Operations given `history=True` return
# `(result, History)` instead of the result alone.

Plane3 = tuple[Point, Vec3, Vec3]
LoftEnd = (
    None
    | tuple[Literal["free"]]
    | tuple[Literal["square"], float, int]
    | tuple[Literal["drafted"], float, float, int]
    | tuple[Literal["leave"], float, float]
)
Helix = tuple[Literal["helix"], Point, Vec3, Point, float, float]
Origin = tuple[int, str, int]

@final
class History:
    """Which faces and edges of an operation's result came from which of its operands.

    Indices are record indices of the result (`body.faces()[i]`) and of each operand (operand 0
    the body operated on, then the tools in order). A change is `"kept"` (the operand face or
    edge, number for number), `"modified"`, `"split"`, `"merged"` or `"generated"`.
    """

    @property
    def face_changes(self) -> list[str]: ...
    @property
    def edge_changes(self) -> list[str]: ...
    @property
    def face_origins(self) -> list[list[Origin]]:
        """Per result face: `(operand, relation, index)`, relation `"face"`, `"offset_of"`,
        `"along_edge"`, `"swept_from"` (a profile curve), `"start_cap"` or `"end_cap"`."""
    @property
    def edge_origins(self) -> list[list[Origin]]: ...
    @property
    def operands(self) -> list[tuple[int, int]]: ...
    def new_faces(self) -> list[int]: ...
    def new_edges(self) -> list[int]: ...
    def generated_faces(self) -> list[int]: ...
    def generated_edges(self) -> list[int]: ...
    def deleted_faces(self, operand: int) -> list[int]: ...
    def deleted_edges(self, operand: int) -> list[int]: ...
    def faces_from_face(self, operand: int, face: int) -> list[int]: ...
    def faces_from_edge(self, operand: int, edge: int) -> list[int]: ...
    def edges_from_edge(self, operand: int, edge: int) -> list[int]: ...
    def vertex_changes(self) -> None:
        """Always raises `KernelGapError`: the kernel carries no history on vertices."""

def revolve(
    profile: Sequence[Curve], origin: Point, axis: Vec3, angle: float = ..., *, cap: bool = True
) -> Body: ...
def loft(
    sections: Sequence[Sequence[Curve]],
    *,
    ruled: bool = False,
    cap: bool = True,
    start: LoftEnd = None,
    end: LoftEnd = None,
) -> Body: ...
def loft_to_point(
    section: Sequence[Curve],
    apex: Point,
    *,
    stations: Sequence[Sequence[Curve]] | None = None,
    params: Sequence[float] | None = None,
) -> Body: ...
def loft_rails(
    sections: Sequence[tuple[Point, Vec3, Sequence[Curve]]],
    rails: Sequence[Sequence[Curve]],
    *,
    tolerance: float = 1e-4,
    relative: bool = True,
    fit: Literal["scale", "stretch"] = "scale",
    cap: bool = True,
) -> Body: ...
def sweep(
    profile: Sequence[Curve],
    path: Sequence[Curve],
    *,
    frame: Literal["follow", "translate"] | Vec3 | None = None,
    cap: bool = True,
) -> Body: ...
def sweep_controlled(
    profile: Sequence[Curve],
    normal: Vec3,
    path: Sequence[Curve | Helix],
    *,
    orientation: Literal["perpendicular", "parallel"] | Vec3 | None = None,
    twist: float = 0.0,
    end_scale: float = 1.0,
    rails: Sequence[Curve] | None = None,
    rail_fit: Literal["scale", "stretch"] = "scale",
    history: bool = False,
) -> Body | tuple[Body, History]: ...
def sweep_stations(
    profile: Sequence[Curve],
    stations: Sequence[Matrix],
    *,
    ends: Literal["capped", "open", "joined"] = "capped",
) -> Body: ...
def screw_sweep(
    profile: Sequence[Curve],
    origin: Point,
    axis: Vec3,
    pitch: float,
    turns: float,
    *,
    tolerance: float = 1e-6,
) -> Body: ...
def thicken(
    body: Body,
    thickness: float,
    *,
    symmetric: bool = False,
    closed: bool = False,
    history: bool = False,
) -> Body | tuple[Body, History]: ...
def offset_solid(
    body: Body, distance: float, *, round: bool = True, history: bool = False
) -> Body | tuple[Body, History]: ...
def offset_sheet(
    body: Body, distance: float, *, history: bool = False
) -> Body | tuple[Body, History]: ...
def hollow(
    body: Body,
    open_faces: Sequence[Face],
    thickness: float,
    *,
    proved: bool = True,
    history: bool = False,
) -> Body | tuple[Body, History]: ...
def offset_faces(
    body: Body, faces: Sequence[Face], distance: float, *, history: bool = False
) -> Body | tuple[Body, History]: ...
def draft(
    body: Body,
    faces: Sequence[Face],
    neutral_origin: Point,
    neutral_normal: Vec3,
    pull: Vec3,
    angle: float,
    *,
    history: bool = False,
) -> Body | tuple[Body, History]: ...
def split(
    body: Body, origin: Point, x_dir: Vec3, y_dir: Vec3, *, history: bool = False
) -> tuple[Any, Any] | None:
    """`(behind, front)` of the plane (normal `x_dir × y_dir`); each a Body, or with history
    a `(Body, History)`. A plane that misses the body gives the whole body on both sides."""
def split_by_sheet(
    body: Body, sheet: Body, face: int = 0, *, history: bool = False
) -> tuple[Any, Any] | None: ...
def section(
    body: Body, origin: Point, x_dir: Vec3, y_dir: Vec3, *, tolerance: float = 1e-6
) -> Body | None: ...
def section_curves(
    body: Body, origin: Point, normal: Vec3, *, tolerance: float = 1e-6
) -> list[Curve]: ...
def imprint(
    body: Body, tool: Body, *, edges_only: bool = False, history: bool = False
) -> tuple[Body | tuple[Body, History], bool]: ...
def boolean(
    operation: Literal["fuse", "cut", "intersect"],
    body: Body,
    tools: Sequence[Body],
    *,
    proved: bool = False,
    history: bool = False,
) -> Body | None | tuple[Body | None, History]: ...
def mirror(body: Body, origin: Point, normal: Vec3) -> Body: ...
def scale(body: Body, factor: float | Vec3, center: Point = (0.0, 0.0, 0.0)) -> Body: ...
def transformed(body: Body, matrix: Matrix) -> Body: ...
def blend(
    body: Body,
    edges: Sequence[Edge],
    sizes: float | Sequence[float],
    *,
    kind: Literal["round", "curvature", "chord", "chamfer"] = "round",
    turn: Literal["mitre", "swept", "auto", "mitre_first"] = "mitre",
    chamfer_corner: Literal["mitre", "facet"] = "mitre",
    setbacks: Sequence[tuple[Vertex, float]] | None = None,
    proved: bool = False,
    history: bool = False,
) -> Body | tuple[Body, History]: ...
def chamfer_sides(
    body: Body,
    edges: Sequence[Edge],
    faces: Sequence[Face],
    distance: float,
    *,
    distance2: float | None = None,
    angle: float | None = None,
    proved: bool = False,
    history: bool = False,
) -> Body | tuple[Body, History]: ...
def fillet_variable(
    body: Body,
    edge: Edge,
    start: Point,
    radii: Sequence[float],
    *,
    degree: int = 1,
    knots: Sequence[float] | None = None,
    proved: bool = False,
    history: bool = False,
) -> Body | tuple[Body, History]: ...
def largest_blend(
    body: Body,
    edges: Sequence[Edge],
    size: float,
    *,
    kind: Literal["round", "curvature", "chord", "chamfer"] = "round",
    budget: int = 22,
) -> tuple[float, Body] | None: ...
def sew(bodies: Sequence[Body], tolerance: float = 1e-6) -> tuple[Body, bool, list[int]]: ...
def gather(bodies: Sequence[Body]) -> Body: ...
def stitch_faces(body: Body, tolerance: float = 1e-6) -> tuple[Body, bool]: ...
def open_edges(body: Body) -> list[int]: ...
def merge_faces(body: Body) -> Body: ...
def heal_body(body: Body, max_gap: float | None = None) -> tuple[Body, dict[str, Any]]: ...
def boundary_distance(
    body: Body, other: Body, width: float = 1e-6
) -> tuple[float, float, tuple[Point, Point] | None]: ...
def meets(body: Body, other: Body, tolerance: float = 1e-6) -> bool: ...

# ---- Sheets turned over ---------------------------------------------------------------------

def reverse_sheet(body: Body) -> tuple[Body, list[int]]:
    """`body`, a sheet, turned over: each face's normal the other way (its surface's u and v
    swapped), the same edges, the placement kept. Also returns, for each record edge of `body`,
    its index in the turned sheet. A body with a closed shell is refused."""

# ---- Curves on a face's surface ---------------------------------------------------------------

def face_silhouette_curves(
    body: Body,
    face: int,
    view: Vec3,
    perspective: bool = False,
    tolerance: float = 1e-6,
) -> list[Curve]:
    """The silhouette curves the kernel traces on record face `face` of `body` seen along
    `view`, or from the eye point `view` when `perspective`, over the face's parameter box (not
    trimmed to its loops), each within `tolerance` of the surface."""

def split_face_by_curves(
    body: Body, face: int, curves: Sequence[Curve], tolerance: float = 1e-6
) -> tuple[Body, list[tuple[int, Point]]]:
    """A copy of `body` with record face `face` cut along `curves` lying on its surface:
    `(body, regions)`, each region a record face of the copy and a point inside it."""

def face_closest_point(body: Body, face: int, point: Vec3) -> tuple[Point, float]:
    """The point of record face `face` of `body`, trimmed to its loops, nearest `point`, and
    its distance: `(nearest, distance)`."""

# ---- Where faces meet -----------------------------------------------------------------------

def face_intersections(
    body: Body, face: int, other: Body, other_face: int
) -> tuple[list[Curve], list[Point]]:
    """The curves and isolated points where record face `face` of `body` meets record face
    `other_face` of `other` (the kernel's face/face intersection), each body as placed: the
    curves trimmed to where both faces are, the points where they touch without crossing."""

# The kernel's opt-in fixes
def fix_names() -> list[str]: ...
def fixes() -> list[str]: ...
def set_fixes(names: Sequence[str]) -> None: ...
