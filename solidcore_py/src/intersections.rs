//! Where two faces meet: the kernel's face/face intersection, as free curves and points.

use std::sync::Arc;

use pyo3::prelude::*;
use solidcore::curve::curve::Curve as KCurve;
use solidcore::intersect::api_intersectors::{intersect_faces, FaceBodies};
use solidcore::kernel::Kernel as KernelSession;
use solidcore::topology::Brep;
use solidcore_ops::order;
use solidcore_ops::session::run_on;
use solidcore_ops::sweep::Curve as SweepCurve;
use solidcore_ops::Error;

use crate::body::Body;
use crate::curve::Curve;
use crate::errors::{detach, failure, Kernel};

type Point = (f64, f64, f64);

/// A kernel curve as the clamped NURBS it is held as, with its interval; `None` for a curve
/// the kernel holds in no B-spline form.
fn nurbs_of(
    k: &KernelSession,
    c: &KCurve,
) -> solidcore::Result<Option<(usize, Vec<[f64; 4]>, Vec<f64>, [f64; 2])>> {
    let Some(b) = c.bspline_part(k)? else {
        return Ok(None);
    };
    let can = b.canonical()?;
    let mut knots = Vec::new();
    for (&u, &m) in can.knots.iter().zip(&can.knot_multiplicities) {
        knots.extend(std::iter::repeat_n(u, m));
    }
    let points = can
        .control_points
        .iter()
        .enumerate()
        .map(|(i, p)| [p.x, p.y, p.z, can.weights.get(i).copied().unwrap_or(1.0)])
        .collect();
    let ivl = c.natural_interval();
    Ok(Some((can.degree, points, knots, [ivl.min(), ivl.max()])))
}

type Found = (Vec<Option<(usize, Vec<[f64; 4]>, Vec<f64>, [f64; 2])>>, Vec<Point>);

/// The curves and the isolated points where record face `face` of `body` meets record face
/// `other_face` of `other` (the kernel's face/face intersection, `SmApiIntersectFaces`, at the
/// first face's tolerance), each body as placed. Returns `(curves, points)`: the curves free
/// NURBS curves trimmed to where both faces are, the points where the faces touch without
/// crossing. Neither body changes; nothing found is two empty lists.
#[pyfunction]
fn face_intersections(
    py: Python<'_>,
    body: Py<Body>,
    face: usize,
    other: Py<Body>,
    other_face: usize,
) -> PyResult<(Vec<Curve>, Vec<Point>)> {
    const OP: &str = "face_intersections";
    detach(py, || {
        let (a, b) = (body.get(), other.get());
        let (ra, rb) = (a.resolved()?, b.resolved()?);
        let (ta, tb) = (ra.topo()?, rb.topo()?);
        let fa = order::face(&ta.order, face).kernel(OP)?;
        let fb = order::face(&tb.order, other_face).kernel(OP)?;
        let same = Arc::ptr_eq(&ra, &rb);
        // each body is copied with its ids kept and released at once, so no two bodies are
        // held locked together
        let copy = |k: &mut KernelSession, held: &solidcore_ops::Body| -> solidcore::Result<Brep> {
            let _ = k;
            held.lock().clone_for_trial_keeping_definitions()
        };
        let found: Option<Found> = run_on(OP, &[("a", &ra.body), ("b", &rb.body)], |k| {
            let mut first = copy(k, &ra.body)?;
            let found = if same {
                intersect_faces(k, FaceBodies::One(&mut first), fa, fb, true)?
            } else {
                let mut second = copy(k, &rb.body)?;
                intersect_faces(k, FaceBodies::Two(&mut first, &mut second), fa, fb, true)?
            };
            let mut curves = Vec::new();
            for c in &found.curves {
                curves.push(nurbs_of(k, c)?);
            }
            let points = found
                .points
                .unwrap_or_default()
                .into_iter()
                .map(|p| (p.x, p.y, p.z))
                .collect();
            Ok(Some((curves, points)))
        })
        .kernel(OP)?;
        let (curves, points) = found.unwrap_or_default();
        let mut out = Vec::new();
        for c in curves {
            let Some((degree, points, knots, interval)) = c else {
                return Err(failure(
                    OP,
                    Error::Unsupported("an intersection curve that is no B-spline"),
                ));
            };
            let rec = SweepCurve::Nurbs {
                degree,
                points,
                knots,
            }
            .to_record()
            .kernel(OP)?;
            out.push(Curve::new(rec.curve, interval));
        }
        Ok((out, points))
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(face_intersections, m)?)
}
