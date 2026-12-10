.. _solidcore:

####################
Running on solidcore
####################

This version of build123d runs on `solidcore <https://github.com/tangency-labs/solidcore>`_,
a B-rep kernel written in Rust, instead of OpenCASCADE. The kernel is reached
through ``solidcore_py``, a Python binding built from the ``solidcore_py/``
directory of this repository. Scripts written for build123d on OpenCASCADE run
unchanged where the kernel can do what they ask; this page lists where the
results look different and what is refused.

**********
Installing
**********

The binding is a compiled package; building it needs a Rust toolchain (1.88 or
later, from `rustup <https://rustup.rs>`_). From a checkout of this repository,
in a fresh virtual environment:

.. code-block:: bash

    pip install ./solidcore_py .

``solidcore_py`` is built with `maturin <https://www.maturin.rs>`_, which pip
fetches by itself. build123d names ``solidcore_py`` as a dependency, so install
the two together (or the binding first); OpenCASCADE (``cadquery-ocp``) is not
needed and is not installed. To build wheels instead:

.. code-block:: bash

    pip install maturin build
    maturin build --release -m solidcore_py/Cargo.toml   # the binding: one abi3 wheel per platform
    python -m build --wheel                              # build123d: pure Python

To check the installation:

.. code-block:: bash

    python -c "from build123d import *; print(Box(1, 2, 3).volume)"

****************
What is the same
****************

The API is build123d's: the builders, algebra mode, objects, operations,
selectors, joints, import and export. Volumes, areas, lengths, bounding boxes
and centres of mass are those OpenCASCADE gives, to the tolerance the
comparison of the example scripts uses (1e-4 relative). Errors
raised by operations are the exception types build123d has always raised
(``ValueError`` for a fillet that is too large, ``RuntimeError`` for a shell
that fails, ``DraftAngleError``, ...); the kernel's own error is attached as the
``__cause__``.

*****************************
What differs from OpenCASCADE
*****************************

These are differences of representation: the same solid described with
other faces, edges or types. They show in counts of sub-shapes and in
``geom_type``, never in volume, area, bounding box or validity.

Seams
    Periodic surfaces (cylinders, cones, tori, spheres) have a seam where
    their parameter wraps round. Where a face made by an operation runs across
    the seam of its surface, the kernel splits it there into two faces with a
    seam edge between them, and splits circles at their seam points, where
    OpenCASCADE keeps one face or one edge. Counts of faces, edges and
    vertices, and the total edge length, can differ for that reason.

Exact types
    The kernel keeps no Bezier kind: a Bezier edge reads ``GeomType.BSPLINE``.
    A plane and a cylinder meet in a polynomial spline, read as ``BSPLINE``
    where OpenCASCADE has an ``ELLIPSE``. The other way round, a spline the
    kernel proves to be a line, circle, plane or cylinder within 1e-4 is read as
    that type (fillet corners, rulings of a loft between parallel sides, the
    straight ends of a twisted extrusion), where OpenCASCADE keeps ``BSPLINE``.
    Collinear edges left by an offset or a split are joined into one.

Free curves share no vertices
    An ``Edge`` or ``Wire`` made on its own (not taken from a face or solid)
    is a free curve; two free edges that meet end to end have equal end points
    but not one shared ``Vertex``. ``Curve.vertices()`` of a ``BuildLine`` of 8
    connected edges counts 16, where OpenCASCADE's fused compound counts 8. A
    builder's ``vertices()`` joins the ones that coincide.

Frames
    A free curve carries no placement: the plane an edge was drawn on is not
    kept, and where an operation needs the normal of a straight edge it uses
    the one leaning most towards +Z, then -Y, then +X. ``Plane(face)`` of a
    planar face of a solid takes its x direction from the face's straight
    edges, the one running most along X (then Y, then Z), which is where
    OpenCASCADE's comes from for extruded faces; the sides of a ``Box`` are the
    exception, which OpenCASCADE runs along Z. A plane with no other
    direction to follow takes the conventional x direction of its normal (+X
    for +Z, -X for -Z, +Y for +X). The order of a solid's sub-shapes differs:
    select by position or type, not by index.

Corners and blends
    Where three chamfered edges meet, the kernel makes one corner face where
    OpenCASCADE makes several. Fillets and chamfers skip seams and edges where
    the faces meet tangentially.

Merged faces
    Booleans and blends merge coplanar faces themselves, so a fuse of two boxes
    sharing a face has 6 faces, as after ``clean()``.

The example and documentation scripts are compared against OpenCASCADE's
results by ``port/scoreboard``; each accepted difference is listed with its
reason in ``port/scoreboard/accepted.toml`` under these categories:
``seam-vertex``, ``shared-vertices``, ``bezier-type`` and ``curve-type``,
``intersection-conic``, exact types read from splines, and collinear edges
joined.

***************
What is refused
***************

Where the kernel cannot do something, build123d raises
``KernelGapError`` (``from build123d import KernelGapError``, a
``NotImplementedError``) rather than return a wrong or empty result. The
message ends with the gap's id in brackets, which is also
``error.operation``:

.. code-block:: python

    try:
        Torus(10, 2, minor_start_angle=0, minor_end_angle=180)
    except KernelGapError as error:
        print(error.operation)  # partial-primitive

.. list-table::
    :header-rows: 1
    :widths: 30 70

    * - Gap id
      - What is refused
    * - ``partial-primitive``
      - a torus with part of its tube (other partial primitives work)
    * - ``asymmetric-chamfer``
      - a chamfer with two distances, or a distance and an angle
    * - ``blend-corner``, ``fillet-tight-arc``, ``fillet-size``
      - a chamfer corner of edges meeting at an angle the blend cannot build; a fillet along an arc tighter than its radius; a fillet the kernel builds only smaller
    * - ``offset-arc``, ``shell``
      - ``Kind.ARC`` offsets with openings; shell or offset of several solids at once
    * - ``shell-extraction``, ``closed-sheet``
      - one shell out of a body with several; a closed shell, or the only face of a closed body (a sphere), as a sheet on its own
    * - ``boolean``, ``sheet-cut-on-boundary``, ``mixed-dimension-boolean``, ``unclean-boolean``
      - booleans the kernel itself fails on (its account of the failure is in the message); sheet booleans that keep faces on the tool's boundary; booleans mixing solids with faces or edges; booleans that keep split faces (``SkipClean``)
    * - ``split``, ``section``
      - a split by anything but a plane, face or shell; some sections (coplanar faces touching along an edge, two cylinders)
    * - ``ray-intersection``, ``touch``, ``projection``, ``project``, ``conical-projection``
      - some axis and face hits, touch tests, projections of faces onto shapes, conical projection
    * - ``hlr``, ``perspective-drawing``, ``silhouette``
      - some hidden-line drawings, a ``Drawing`` with a focus, silhouettes
    * - ``distance``, ``inertia``, ``oriented-bounding-box``
      - distances between some kinds of shape; the inertia of a face or an edge; the oriented box of nothing
    * - ``history``
      - ``Select.LAST`` / ``Select.NEW`` of vertices, and records of OpenCASCADE algorithms
    * - ``curves``, ``tangent-constructions``, ``curve-placement``, ``offset-curve``
      - curve methods not yet available; tangent constructions on other than lines and circles; the location of a free edge; an offset curve kept as such
    * - ``faces``, ``surface-kind``, ``unbounded-face``, ``extrusion-direction``
      - face methods not yet available; surfaces without an extrusion or revolution kind; infinite faces
    * - ``offset-2d``, ``offset-profile``, ``offset-extension``, ``fillet-whole-curve``
      - offsets of open wires and curved faces; planar offsets that change topology; ``Kind.INTERSECTION`` or ``Kind.TANGENT`` offsets that must extend a curve other than a line to its neighbour; a 2D round that takes a whole curve
    * - ``surface-constraints``, ``surface-from-points``, ``gordon-point``, ``gordon-rational``, ``face-on-surface``
      - surface filling and fitting; Gordon surfaces from points or rational curves; a loop round a periodic surface
    * - ``uv-face``, ``uv-write``, ``uv-tessellation``
      - writing shapes into a face's parameter space, and parameter-space copies the kernel does not provide
    * - ``loft-matching``
      - a loft through sections with different numbers of edges that are not planar, have pieces that can't be fitted closely, or come out as walls the kernel can't orient or check
    * - ``sweep-fold``
      - a sweep whose section reaches past the radius of the path's tightest bend, so that its wall folds through itself (OCCT builds such a body without noticing)
    * - ``extrude-until``, ``draft``, ``thicken``, ``unfold``
      - extrusions stopped by a target they reach round; drafts of faces the kernel cannot offset; sheets whose walls meet once thickened; unfolding anything but planes and cylinders
    * - ``seam-vertex``, ``merge-faces``, ``heal``, ``to-splines``, ``convexity``
      - a circle's seam vertex kept through a fuse; flat spline faces ``clean()`` cannot merge; healing; conversion to splines; convexity at a face corner
    * - ``step-units``, ``step-curves``, ``step-import``, ``brep``, ``mesh-primitives``
      - STEP in units other than mm; edges and wires in STEP; STEP files the reader refuses; OpenCASCADE's BREP format; primitive detection in STL meshes
    * - ``stroke-fuse``, ``text``
      - single-line text whose strokes the planar fuse fails on; text features not yet available
    * - ``occt-shape``, ``occt-object``, ``occt-adaptor``
      - an OpenCASCADE object handed to build123d, or asked for (see below)

**************
Errors as data
**************

Every kernel failure is a ``KernelError`` (``from build123d import
KernelError``) whose attributes describe it: ``operation`` (the binding call),
``kind`` (the kernel's name for the failure, such as ``TooLarge`` or
``NoRoom``), ``detail``, ``code`` and ``routine`` (where in the kernel), and
``remedy``: ``resize``, ``change_input``, ``unsupported``, ``more_fuel``
(the kernel ran out of steps) or ``report`` (a kernel defect, worth reporting
with the input). For ``resize`` the kernel often computes the size that would
build, in ``fit``:

.. code-block:: python

    box = Box(10, 10, 2)
    try:
        box.fillet(3, box.edges())
    except ValueError as error:
        cause = error.__cause__        # the kernel's KernelRefusalError
        print(cause.kind, cause.remedy, f"{cause.fit['size']:.2f}")  # TooLarge resize 0.99

The subclasses say what can be done: ``KernelArgumentError`` (an argument
refused before the kernel ran), ``KernelRefusalError`` (cannot be built as
asked; see ``remedy`` and ``fit``), ``KernelGapError`` (not supported),
``KernelDefectError`` (the kernel is at fault) and ``EmptyResultError``. A
refused boolean's ``ValueError`` message ends with the kernel's account, e.g.
``[failure NotOneFoot; in ... (code 6); no remedy named]``.

***********
Strict mode
***********

An operation can succeed and still return something wrong: an empty shape, or
a shape with a defect. Strict mode checks for that. It is off by default and
turned on with:

.. code-block:: python

    import build123d
    build123d.set_strict(True)

or with the environment variable ``BUILD123D_STRICT=1``, read when build123d is
imported (``build123d.strict.strict_mode()`` turns it on for a ``with``
block). In strict mode a boolean, a solid or face operation (fillet, chamfer,
extrude, revolve, loft, sweep, offset, shell, thicken, draft, split, clean) or
a builder step raises instead of returning:

- ``UnexpectedEmptyError`` when the result is empty but its inputs show it
  cannot be: a fuse of shapes that are not all empty, a cut where some vertex
  of the shape cut lies clear of every tool, an intersection where a vertex of
  one side lies inside a solid of the other. An intersection of shapes apart,
  or a cut by a tool that encloses the shape, is still allowed to be empty.
- ``InvalidResultError`` when the kernel's validity check (the one
  ``Shape.is_valid`` runs) finds a defect; ``error.detail`` holds its report.

Both are ``StrictModeError``, a ``KernelError``, and ``error.operation`` names
the operation (``"fuse"``, ``"fillet"``, ``"BuildPart (Mode.SUBTRACT)"``). An
operation made of others checks once, at the outside. The validity check
costs a few milliseconds per result body (about 20 ms for a filleted box),
so strict mode is meant for testing and for finding where a model goes wrong.

***************************
OpenCASCADE-only interfaces
***************************

There are no OCP objects. ``Shape.wrapped`` is not a ``TopoDS_Shape`` but a
kernel value: a ``solidcore_py.Body`` for a solid, a face, edge or vertex view
of a body for a sub-shape, a ``solidcore_py.Curve`` for a free edge, and a
group of values for a compound. Code that passes ``wrapped`` to OCP functions,
builds shapes from OCP objects (``Shape(TopoDS_...)``), or reads
``Vector.wrapped``, ``Plane.wrapped``, ``Location.wrapped`` as ``gp_*`` objects
does not work; the build123d API is the way in. Methods that return
OpenCASCADE objects (``Edge.geom_adaptor()``) and the BREP format (``export_brep``, ``import_brep``) raise ``KernelGapError``.
STEP, STL, 3MF, glTF, SVG and DXF work, as does pickling.

*****************
Performance notes
*****************

Models take longer to build than on OpenCASCADE: across the example and
documentation scripts the median is about two and a half times as long, and
a few scripts take ten times as long or more. build123d itself imports in
under a second, against two to three seconds with OpenCASCADE, so short
scripts can finish sooner. Most of the time is spent in the kernel, which
proves the result of each operation. What is slowest:

- Sweeps, fillets, booleans of many faces and extrusions of faces with
  hundreds of holes take seconds where OpenCASCADE takes a fraction of one.
- Circular chamfers are 25 to 40 times slower than fillets of the same edges:
  the kernel proves each section of a chamfer it generates.
- Splitting a sheet result into its faces copies the whole body once per
  face, and measurements such as a face's normal at a point cost
  milliseconds each on large bodies.
- Strict mode adds a validity check of about 20 ms per result on a body of a
  few dozen faces; a body already checked is not checked again.

``port/PERFORMANCE.md`` in the repository has the measurements, script by
script.
