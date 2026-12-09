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
def extrude(profile: Sequence[Curve], direction: Vec3, distance: float) -> Body: ...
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
