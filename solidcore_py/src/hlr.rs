//! Hidden lines and silhouettes for drawings: the kernel's exact orthographic hidden-line
//! removal ([`solidcore_ops::hlr`]) on a scene of bodies.
//!
//! Each kernel body is prepared once; a body with a rigid placement is placed in the scene by
//! it, so instances of one part are prepared once. The drawing comes back on the view's screen
//! plane: `(p · x, p · y)` for the view's axes `x` and `y` (`x = direction × up`,
//! `y = x × direction`), each line in pieces of one visibility, each piece as lines, circular
//! arcs, cubic and rational quadratic Béziers where the projection is exact and chords where
//! it is sampled, with how exactly it stands for the projected curve.

use std::collections::HashMap;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyTuple};
use solidcore_ops::hlr::{
    self, CurveAccuracy, Drawing, Options, Placement, Prepared, Source, View, Visibility, Workers,
};
use solidcore_ops::{affine, Error};
use solidcore_record::{Seg2, Vec3};

use crate::body::{Body, Resolved};
use crate::curve::Curve;
use crate::errors::{detach, failure, KResult};
use crate::place::Matrix;

/// Runs the kernel's hidden-line work on scoped threads.
struct Threads;

impl Workers for Threads {
    fn run(&self, count: usize, work: &(dyn Fn() + Sync)) -> bool {
        std::thread::scope(|s| {
            let handles: Vec<_> = (0..count).map(|_| s.spawn(work)).collect();
            // Join every thread: one left unjoined that panicked would panic the scope.
            let mut ran = false;
            for h in handles {
                ran |= h.join().is_ok();
            }
            ran
        })
    }
}

fn hlr_failure(operation: &str, e: &hlr::HlrError) -> crate::errors::Failure {
    use hlr::HlrError as H;
    match e {
        H::Cancelled => failure(operation, Error::Cancelled),
        H::Unsupported(what) => crate::errors::gap(operation, what),
        H::Invalid(what) if what.starts_with("view") => crate::errors::argument(operation),
        H::Invalid(what) | H::Budget(what) => failure(
            operation,
            Error::Refused {
                operation: "hidden lines",
                reason: what,
            },
        ),
        H::Internal(what) => failure(operation, Error::Internal(format!("hidden lines: {what}"))),
    }
}

fn v3(p: [f64; 3]) -> Vec3 {
    Vec3::new(p[0], p[1], p[2])
}

fn proper_rigid(m: &Matrix) -> bool {
    affine::is_rigid(m, 1e-9, 1e-9) && affine::linear_determinant(m) > 0.0
}

/// The prepared bodies of a scene and the placement of each body in it.
struct Scene {
    prepared: Vec<Prepared>,
    placements: Vec<Placement>,
}

fn scene(operation: &str, bodies: &[&Body], opts: &Options) -> KResult<Scene> {
    let mut prepared = Vec::new();
    let mut index: HashMap<usize, usize> = HashMap::new();
    let mut placements = Vec::with_capacity(bodies.len());
    for body in bodies {
        let m = body.placement_matrix();
        let (base, motion): (Arc<Resolved>, Option<Matrix>) = match m {
            Some(m) if proper_rigid(&m) => (Arc::clone(body.base()), Some(m)),
            Some(_) => (body.resolved()?, None),
            None => (Arc::clone(body.base()), None),
        };
        let key = Arc::as_ptr(&base) as usize;
        let at = match index.get(&key) {
            Some(&i) => i,
            None => {
                let topo = base.topo()?;
                prepared.push(
                    hlr::prepare(&topo.record, opts).map_err(|e| hlr_failure(operation, &e))?,
                );
                index.insert(key, prepared.len() - 1);
                prepared.len() - 1
            }
        };
        // Kernel convention: rows 0-2 are the images of the axes, row 3 the translation.
        let (rotation, translation) = match motion {
            Some(m) => (
                [m[0], m[1], m[2]].map(|r| Vec3::new(r[0], r[1], r[2])),
                Vec3::new(m[3][0], m[3][1], m[3][2]),
            ),
            None => (
                [
                    Vec3::new(1.0, 0.0, 0.0),
                    Vec3::new(0.0, 1.0, 0.0),
                    Vec3::new(0.0, 0.0, 1.0),
                ],
                Vec3::new(0.0, 0.0, 0.0),
            ),
        };
        placements.push(Placement {
            body: at,
            rotation,
            translation,
        });
    }
    Ok(Scene {
        prepared,
        placements,
    })
}

fn seg<'py>(py: Python<'py>, s: &Seg2) -> PyResult<Bound<'py, PyTuple>> {
    let p = |v: &solidcore_record::Vec2| (v.x, v.y);
    match s {
        Seg2::Line { a, b } => ("line", p(a), p(b)).into_pyobject(py),
        Seg2::Arc {
            center,
            radius,
            start,
            sweep,
        } => ("arc", p(center), *radius, *start, *sweep).into_pyobject(py),
        Seg2::Cubic { p0, p1, p2, p3 } => ("cubic", p(p0), p(p1), p(p2), p(p3)).into_pyobject(py),
        Seg2::Conic { a, apex, b, w } => ("conic", p(a), p(apex), p(b), *w).into_pyobject(py),
        Seg2::Bezier { n, p: ctrl } => {
            let pts: Vec<(f64, f64)> = ctrl.iter().take(usize::from(*n) + 1).map(p).collect();
            ("bezier", pts).into_pyobject(py)
        }
    }
}

fn accuracy<'py>(py: Python<'py>, a: &CurveAccuracy) -> PyResult<Bound<'py, PyTuple>> {
    match a {
        CurveAccuracy::Analytic => ("analytic", 0.0).into_pyobject(py),
        CurveAccuracy::Bounded { max_deviation_mm } => {
            ("bounded", *max_deviation_mm).into_pyobject(py)
        }
        CurveAccuracy::Sampled {
            max_sample_deviation_mm,
        } => ("sampled", *max_sample_deviation_mm).into_pyobject(py),
    }
}

fn visibility(v: Visibility) -> &'static str {
    match v {
        Visibility::Visible => "visible",
        Visibility::Hidden => "hidden",
        Visibility::Uncertain => "uncertain",
    }
}

/// One drawn piece: a stretch of a line of one visibility.
#[pyclass(frozen, module = "solidcore_py", get_all)]
pub struct DrawnPiece {
    /// The piece's parameter range on its source edge's curve (for an edge).
    t: (f64, f64),
    /// "visible", "hidden" or "uncertain" (it may be hidden).
    visibility: &'static str,
    /// Drawn by another piece: a hidden or uncertain piece under a visible one, or a duplicate.
    covered: bool,
    /// The piece on screen: `("line", a, b)`, `("arc", centre, radius, start, sweep)` (angles
    /// in radians, a positive sweep anticlockwise), `("cubic", p0, p1, p2, p3)`,
    /// `("conic", a, apex, b, weight)` (a rational quadratic Bézier, end weights 1) or
    /// `("bezier", points)`.
    segments: Py<PyList>,
    /// How exactly the segments stand for the projected curve: `("analytic", 0.0)`,
    /// `("bounded", max deviation mm)` or `("sampled", max deviation at samples mm)`.
    accuracy: Py<PyTuple>,
}

/// One drawn line: an edge or a silhouette of one body of the scene, in pieces.
#[pyclass(frozen, module = "solidcore_py", get_all)]
pub struct DrawnLine {
    /// Index of the body in the bodies drawn.
    body: usize,
    /// "edge" or "silhouette".
    source: &'static str,
    /// The body's edge drawn (`Body.edges()` order), for an edge.
    edge: Option<usize>,
    /// Whether the edge joins its faces tangentially.
    tangent: bool,
    /// For a silhouette, the first face of the faces on its surface.
    face: Option<usize>,
    /// The pieces, in order along the line.
    pieces: Vec<Py<DrawnPiece>>,
}

/// A hidden-line drawing of a scene of bodies.
#[pyclass(frozen, module = "solidcore_py", get_all)]
pub struct HiddenLines {
    /// The screen's x axis in space.
    x_axis: (f64, f64, f64),
    /// The screen's y axis in space.
    y_axis: (f64, f64, f64),
    /// The direction of sight.
    direction: (f64, f64, f64),
    /// The drawn lines.
    lines: Vec<Py<DrawnLine>>,
    /// Faces outside the subset the kernel draws exactly, `(body, face, reason)`: their
    /// silhouettes are missing and what they could hide is uncertain.
    unsupported: Vec<(usize, usize, &'static str)>,
    /// What the drawing took: counts of tracks, silhouettes, crossings, pieces, rays.
    stats: Py<PyDict>,
}

fn convert(py: Python<'_>, view: &View, d: &Drawing) -> PyResult<HiddenLines> {
    let t3 = |v: Vec3| (v.x, v.y, v.z);
    let mut lines = Vec::with_capacity(d.lines.len());
    for l in &d.lines {
        let mut pieces = Vec::with_capacity(l.pieces.len());
        for p in &l.pieces {
            let segments = p
                .geometry
                .iter()
                .map(|s| seg(py, s))
                .collect::<PyResult<Vec<_>>>()?;
            pieces.push(Py::new(
                py,
                DrawnPiece {
                    t: (p.t[0], p.t[1]),
                    visibility: visibility(p.visibility),
                    covered: p.covered,
                    segments: PyList::new(py, segments)?.unbind(),
                    accuracy: accuracy(py, &p.accuracy)?.unbind(),
                },
            )?);
        }
        let (source, edge, tangent, face) = match l.source {
            Source::Edge { edge, tangent } => ("edge", Some(edge), tangent, None),
            Source::Silhouette { face } => ("silhouette", None, false, Some(face)),
        };
        lines.push(Py::new(
            py,
            DrawnLine {
                body: l.placement,
                source,
                edge,
                tangent,
                face,
                pieces,
            },
        )?);
    }
    let stats = PyDict::new(py);
    let s = &d.stats;
    stats.set_item("tracks", s.tracks)?;
    stats.set_item("silhouettes", s.silhouettes)?;
    stats.set_item("crossings", s.crossings)?;
    stats.set_item("pieces", s.pieces)?;
    stats.set_item("uncertain_pieces", s.uncertain_pieces)?;
    stats.set_item("uncertain_uncovered", s.uncertain_uncovered)?;
    stats.set_item("covered_pieces", s.covered_pieces)?;
    stats.set_item("rays", s.rays)?;
    Ok(HiddenLines {
        x_axis: t3(view.x),
        y_axis: t3(view.y),
        direction: t3(view.d),
        lines,
        unsupported: d
            .unsupported
            .iter()
            .map(|u| (u.placement, u.face, u.reason))
            .collect(),
        stats: stats.unbind(),
    })
}

fn options(tangent_edges: bool, freeform: bool, threads: usize) -> Options {
    Options {
        tangent_edges,
        freeform,
        threads,
        ..Options::default()
    }
}

/// The hidden-line drawing of `bodies` seen along `direction` (the direction of sight, from
/// the eye into the scene) with `up` up the screen: orthographic, exact where the projection
/// is (lines, circles and conics), sampled with a stated accuracy elsewhere. Edges between
/// tangent faces are drawn when `tangent_edges`; freeform faces' silhouettes are traced when
/// `freeform` (slow). `threads`: 0 for one per core, 1 for the calling thread.
#[pyfunction]
#[pyo3(signature = (bodies, direction, up = (0.0, 0.0, 1.0), *, tangent_edges = true, freeform = false, threads = 0))]
fn hidden_lines(
    py: Python<'_>,
    bodies: Vec<PyRef<'_, Body>>,
    direction: [f64; 3],
    up: (f64, f64, f64),
    tangent_edges: bool,
    freeform: bool,
    threads: usize,
) -> PyResult<HiddenLines> {
    const OP: &str = "hidden_lines";
    let list: Vec<&Body> = bodies.iter().map(|b| &**b).collect();
    let opts = options(tangent_edges, freeform, threads);
    let (view, drawing) = detach(py, || {
        let view =
            View::new(v3(direction), v3([up.0, up.1, up.2])).map_err(|e| hlr_failure(OP, &e))?;
        let s = scene(OP, &list, &opts)?;
        let d = if threads == 1 {
            hlr::hidden_lines(&s.prepared, &s.placements, &view, &opts, &|| false)
        } else {
            hlr::hidden_lines_on(
                &s.prepared,
                &s.placements,
                &view,
                &opts,
                &|| false,
                &Threads,
            )
        }
        .map_err(|e| hlr_failure(OP, &e))?;
        Ok((view, d))
    })?;
    convert(py, &view, &drawing)
}

/// One curved face's silhouette on screen.
#[pyclass(frozen, module = "solidcore_py", get_all)]
pub struct Silhouette {
    /// The first face of the faces on its surface (`Body.faces()` order).
    face: usize,
    /// The silhouette on screen, as `DrawnPiece.segments`.
    segments: Py<PyList>,
    /// How exactly the segments stand for it, as `DrawnPiece.accuracy`.
    accuracy: Py<PyTuple>,
    /// Points along it on screen, from start to end.
    points: Vec<(f64, f64)>,
    /// The silhouette as the exact curve in space where it is a spline (a revolution's profile
    /// turned onto its outline), else `None`.
    curve: Option<Py<Curve>>,
}

/// The silhouettes of `body`'s curved faces seen along `direction` with `up` up the screen,
/// on the screen plane of `hidden_lines`, without hidden-line removal.
#[pyfunction]
#[pyo3(signature = (body, direction, up = (0.0, 0.0, 1.0), *, freeform = false))]
fn silhouettes(
    py: Python<'_>,
    body: PyRef<'_, Body>,
    direction: [f64; 3],
    up: (f64, f64, f64),
    freeform: bool,
) -> PyResult<Vec<Py<Silhouette>>> {
    const OP: &str = "silhouettes";
    let b: &Body = &body;
    let opts = options(true, freeform, 1);
    let found = detach(py, || {
        let view =
            View::new(v3(direction), v3([up.0, up.1, up.2])).map_err(|e| hlr_failure(OP, &e))?;
        let s = scene(OP, &[b], &opts)?;
        let (Some(def), Some(p)) = (s.prepared.first(), s.placements.first()) else {
            return Ok(Vec::new());
        };
        hlr::silhouettes(def, p, &view, &opts).map_err(|e| hlr_failure(OP, &e))
    })?;
    found
        .into_iter()
        .map(|s| {
            let segments = s
                .geometry
                .iter()
                .map(|g| seg(py, g))
                .collect::<PyResult<Vec<_>>>()?;
            let curve = match s.exact {
                Some((c, interval, _)) => Some(Py::new(py, Curve::new(c, interval))?),
                None => None,
            };
            Py::new(
                py,
                Silhouette {
                    face: s.face,
                    segments: PyList::new(py, segments)?.unbind(),
                    accuracy: accuracy(py, &s.accuracy)?.unbind(),
                    points: s.points.iter().map(|p| (p[0], p[1])).collect(),
                    curve,
                },
            )
        })
        .collect()
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<DrawnPiece>()?;
    m.add_class::<DrawnLine>()?;
    m.add_class::<HiddenLines>()?;
    m.add_class::<Silhouette>()?;
    m.add_function(wrap_pyfunction!(hidden_lines, m)?)?;
    m.add_function(wrap_pyfunction!(silhouettes, m)?)
}
