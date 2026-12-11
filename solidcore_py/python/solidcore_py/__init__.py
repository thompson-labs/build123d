# SPDX-License-Identifier: Apache-2.0
"""Python bindings to the solidcore B-rep kernel.

The API is the kernel interface a CAD library calls: immutable :class:`Body` values (solids
and sheets) with lazy placement, primitives, booleans, sub-shape views (:class:`Face`,
:class:`Edge`, :class:`Vertex`, :class:`Shell`) with adjacency, measures, validity checks,
recognised surface and curve types, tessellation, STEP and native ``.smb`` exchange, and
fillet, chamfer and shell. Failures raise :class:`KernelError` subclasses that carry the
kernel's description of the failure as attributes.

Placements are 4x4 matrices acting on column vectors, ``p' = M @ (x, y, z, 1)``.
"""

from ._core import (
    SOLIDCORE_REVISION,
    Body,
    CheckReport,
    Curve,
    CurveType,
    Edge,
    Face,
    Mesh,
    Shell,
    SurfaceType,
    Vertex,
    __version__,
    chamfer,
    cut,
    export_step,
    extrude,
    fillet,
    fuse,
    import_step,
    intersect,
    make_box,
    make_cone,
    make_cylinder,
    make_sphere,
    make_torus,
    make_wedge,
    planar_face,
    shell,
    tessellate,
)
from ._errors import (
    EmptyResultError,
    KernelArgumentError,
    KernelDefectError,
    KernelError,
    KernelGapError,
    KernelRefusalError,
)

__all__ = [
    "SOLIDCORE_REVISION",
    "Body",
    "CheckReport",
    "Curve",
    "CurveType",
    "Edge",
    "EmptyResultError",
    "Face",
    "KernelArgumentError",
    "KernelDefectError",
    "KernelError",
    "KernelGapError",
    "KernelRefusalError",
    "Mesh",
    "Shell",
    "SurfaceType",
    "Vertex",
    "__version__",
    "chamfer",
    "cut",
    "export_step",
    "extrude",
    "fillet",
    "fuse",
    "import_step",
    "intersect",
    "make_box",
    "make_cone",
    "make_cylinder",
    "make_sphere",
    "make_torus",
    "make_wedge",
    "planar_face",
    "shell",
    "tessellate",
]

# Files and exchange
import copyreg as _copyreg  # noqa: E402

from ._core import (  # noqa: E402
    DrawnLine,
    DrawnPiece,
    HiddenLines,
    MeshBuffers,
    Silhouette,
    StepBody,
    StepNode,
    body_from_mesh,
    curve_from_bytes,
    curve_to_bytes,
    dxf_entities,
    export_step_assembly,
    hidden_lines,
    import_step_assembly,
    mesh,
    mesh_many,
    silhouettes,
)


def _reduce_curve(curve: Curve) -> tuple:
    """Pickle a free curve as its compact bytes."""
    return (curve_from_bytes, (curve_to_bytes(curve),))


_copyreg.pickle(Curve, _reduce_curve)

__all__ += [
    "DrawnLine",
    "DrawnPiece",
    "HiddenLines",
    "MeshBuffers",
    "Silhouette",
    "StepBody",
    "StepNode",
    "body_from_mesh",
    "curve_from_bytes",
    "curve_to_bytes",
    "dxf_entities",
    "export_step_assembly",
    "hidden_lines",
    "import_step_assembly",
    "mesh",
    "mesh_many",
    "silhouettes",
]

# Curves, wires and planar profiles
from ._core import (  # noqa: E402
    Wire,
    boolean2d,
    boundary_surface,
    face_on_surface,
    gordon_surface,
    make_face,
    offset_profile,
    plane_of,
    ruled_surface,
    tangent_circles,
)

__all__ += [
    "Wire",
    "boolean2d",
    "boundary_surface",
    "face_on_surface",
    "gordon_surface",
    "make_face",
    "offset_profile",
    "plane_of",
    "ruled_surface",
    "tangent_circles",
]

# Solid modelling: solids from profiles, booleans with options, blends, history, repair.
from ._core import (  # noqa: E402
    History,
    blend,
    boolean,
    boundary_distance,
    chamfer_sides,
    draft,
    fillet_variable,
    gather,
    heal_body,
    hollow,
    imprint,
    largest_blend,
    loft,
    loft_rails,
    loft_to_point,
    meets,
    merge_faces,
    mirror,
    offset_faces,
    offset_sheet,
    offset_solid,
    open_edges,
    revolve,
    scale,
    screw_sweep,
    section,
    section_curves,
    sew,
    split,
    split_by_sheet,
    stitch_faces,
    sweep,
    sweep_controlled,
    sweep_stations,
    thicken,
    transformed,
)

__all__ += [
    "History",
    "blend",
    "boolean",
    "boundary_distance",
    "chamfer_sides",
    "draft",
    "fillet_variable",
    "gather",
    "heal_body",
    "hollow",
    "imprint",
    "largest_blend",
    "loft",
    "loft_rails",
    "loft_to_point",
    "meets",
    "merge_faces",
    "mirror",
    "offset_faces",
    "offset_sheet",
    "offset_solid",
    "open_edges",
    "revolve",
    "scale",
    "screw_sweep",
    "section",
    "section_curves",
    "sew",
    "split",
    "split_by_sheet",
    "stitch_faces",
    "sweep",
    "sweep_controlled",
    "sweep_stations",
    "thicken",
    "transformed",
]

# Sheets turned over
from solidcore_py._core import reverse_sheet  # noqa: E402

__all__ += ["reverse_sheet"]

# Curves on a face's surface: silhouettes and cuts
from solidcore_py._core import (  # noqa: E402
    face_closest_point,
    face_silhouette_curves,
    split_face_by_curves,
)

__all__ += ["face_closest_point", "face_silhouette_curves", "split_face_by_curves"]

# Where faces meet
from solidcore_py._core import face_intersections  # noqa: E402

__all__ += ["face_intersections"]

# The kernel's opt-in fixes: every one is on from import (see README.md); the SOLIDCORE_FIXES
# environment variable or set_fixes() chooses others.
import os as _os  # noqa: E402

from solidcore_py._core import fix_names, fixes, set_fixes  # noqa: E402


def _fixes_named(value: str) -> list[str]:
    """The fixes a SOLIDCORE_FIXES value names.

    Comma-separated words read in order: ``all`` turns every fix on, ``none`` every fix off,
    a fix's name turns it on and ``-name`` turns it off. The set starts empty, or with every
    fix on when the first word is a ``-name``: ``-keep_exact_pcurves`` is every fix but one.
    """
    words = [w.strip() for w in value.split(",") if w.strip()]
    known = fix_names()
    on = set(known) if words and words[0].startswith("-") else set()
    for word in words:
        name = word.lstrip("-")
        if word == "all":
            on = set(known)
        elif word == "none":
            on = set()
        elif name not in known:
            raise ValueError(
                f"SOLIDCORE_FIXES names {name!r}, which is not one of the kernel's fixes: "
                + ", ".join(known)
            )
        elif word.startswith("-"):
            on.discard(name)
        else:
            on.add(name)
    return sorted(on)


if "SOLIDCORE_FIXES" in _os.environ:
    set_fixes(_fixes_named(_os.environ["SOLIDCORE_FIXES"]))

__all__ += ["fix_names", "fixes", "set_fixes"]
