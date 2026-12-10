//! Curves on a face's surface: the silhouette curves the kernel traces on a face for a view, and a
//! copy of a body with one of its faces cut along curves lying on it.
//!
//! The silhouette is the surface's own (`Surface::create_silhouette_curves`, the kernel's
//! silhouette tracer) over the face's parameter box, not trimmed to the face's loops. The cut is
//! [`solidcore_ops::trim::split_face_by_curves`]: the kernel's merge of curves on a surface.
//! The nearest point of a trimmed face is the kernel's closest-point measure on that face alone.

use pyo3::prelude::*;
use solidcore::curve::from_parameters::record_of;
use solidcore::Point3;
use solidcore_ops::session::run;

use crate::body::Body;
use crate::curve::Curve;
use crate::curve_ext::{checked, sweep_curve};
use crate::errors::{argument, detach, KResult, Kernel};
use crate::op_args::hold;

type Point = (f64, f64, f64);

/// The silhouette curves of `body`'s record face `face` seen along `view` (a direction), or
/// from the eye point `view` when `perspective`: the curves where the surface's normal is square
/// to the line of sight, as the kernel's silhouette tracer finds them over the face's parameter
/// box, each fitted within `tolerance` of the surface. The face's loops do not trim them.
#[pyfunction]
#[pyo3(signature = (body, face, view, perspective = false, tolerance = 1e-6))]
fn face_silhouette_curves(
    py: Python<'_>,
    body: Py<Body>,
    face: usize,
    view: [f64; 3],
    perspective: bool,
    tolerance: f64,
) -> PyResult<Vec<Curve>> {
    const OP: &str = "face_silhouette_curves";
    if !(tolerance.is_finite() && tolerance > 0.0) || view.iter().any(|x| !x.is_finite()) {
        return Err(crate::errors::value_error(
            "the view and the tolerance must be finite, the tolerance positive",
        ));
    }
    detach(py, || {
        let b = body.get();
        let topo = b.topo()?;
        let f = topo.record.faces.get(face).ok_or_else(|| argument(OP))?;
        let nurbs = match &f.nurbs {
            Some(n) => Some(solidcore_convert::surface(n).map_err(|_| argument(OP))?),
            None => None,
        };
        // A surface the record labels by how it was made (a sweep, say) is traced on the
        // exact B-spline form the record keeps for it
        let (label, nurbs) = match solidcore_convert::surface(&f.surface) {
            Ok(label) => (label, nurbs),
            Err(_) => (nurbs.ok_or_else(|| argument(OP))?, None),
        };
        let domain = f.domain;
        let found = run(OP, |k| {
            let made = solidcore::surface::face_surface::face_surface(
                k,
                &label,
                nurbs.as_ref(),
                domain,
                &[],
            )?;
            let (curves, _uv) = made.surface.create_silhouette_curves(
                k,
                &made.uv_domain,
                Point3::new(view[0], view[1], view[2]),
                perspective,
                Some(tolerance),
                None,
            )?;
            let mut out = Vec::with_capacity(curves.len());
            for c in &curves {
                let back = record_of(k, c, &c.natural_interval())?;
                out.push((back.nurbs.unwrap_or(back.curve), back.interval));
            }
            Ok(Some(out))
        })
        .kernel(OP)?
        .ok_or_else(|| argument(OP))?;
        found
            .into_iter()
            .map(|(c, interval)| {
                let rec = solidcore_convert::record_curve(c).map_err(|_| argument(OP))?;
                checked(rec, interval, OP)
            })
            .collect::<KResult<Vec<_>>>()
    })
}

/// A copy of `body` with its record face `face` cut along `curves`, which lie on the face's
/// surface within `tolerance`: `(body, regions)`, the regions the face became, at least two, each
/// its record face in the copy and a point inside it. Each closed run of curves, on itself or
/// ending on the face's boundary, bounds a region; a curve left hanging is refused.
#[pyfunction]
#[pyo3(signature = (body, face, curves, tolerance = 1e-6))]
fn split_face_by_curves(
    py: Python<'_>,
    body: Py<Body>,
    face: usize,
    curves: Vec<PyRef<'_, Curve>>,
    tolerance: f64,
) -> PyResult<(Body, Vec<(usize, Point)>)> {
    const OP: &str = "split_face_by_curves";
    let held = hold(&curves);
    detach(py, || {
        let b = body.get();
        let r = b.resolved()?;
        let topo = r.topo()?;
        let sweep = held
            .iter()
            .map(|h| sweep_curve(h, OP))
            .collect::<KResult<Vec<_>>>()?;
        let (made, regions) =
            solidcore_ops::trim::split_face_by_curves(&r.body, &topo.order, face, &sweep, tolerance)
                .kernel(OP)?;
        Ok((
            Body::from_ops(made),
            regions
                .iter()
                .map(|g| (g.face, (g.inside[0], g.inside[1], g.inside[2])))
                .collect(),
        ))
    })
}

/// The point of `body`'s record face `face`, trimmed to its loops, nearest `point`, and its
/// distance: `(nearest, distance)`. The kernel measures the face's interior, edges and vertices
/// on their exact geometry, so a point is never caught at a far-side stationary point of a
/// closed surface.
#[pyfunction]
fn face_closest_point(
    py: Python<'_>,
    body: Py<Body>,
    face: usize,
    point: [f64; 3],
) -> PyResult<(Point, f64)> {
    const OP: &str = "face_closest_point";
    detach(py, || {
        let b = body.get();
        let r = b.resolved()?;
        let topo = r.topo()?;
        if face >= topo.record.faces.len() {
            return Err(argument(OP));
        }
        let mut edges: Vec<usize> = Vec::new();
        for e in topo.adjacency.face_edges.get(face).into_iter().flatten() {
            if !edges.contains(e) {
                edges.push(*e);
            }
        }
        let found = r
            .body
            .closest_to_point(&topo.order, &[face], &edges, point)
            .kernel(OP)?
            .ok_or_else(|| argument(OP))?;
        Ok(((found.to[0], found.to[1], found.to[2]), found.distance))
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(face_silhouette_curves, m)?)?;
    m.add_function(wrap_pyfunction!(split_face_by_curves, m)?)?;
    m.add_function(wrap_pyfunction!(face_closest_point, m)?)?;
    Ok(())
}
