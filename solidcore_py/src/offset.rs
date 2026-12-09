//! Offsets of whole bodies and of chosen faces: grow or shrink a solid, thicken a sheet, move
//! or draft faces. Each works on a copy, so the body passed in is left as it was.

use pyo3::prelude::*;

use crate::body::Body;
use crate::errors::{detach, Kernel};

/// Record indices of faces given by index: the indices in order, repeated ones once.
fn face_indices(faces: Vec<usize>) -> Vec<usize> {
    let mut out: Vec<usize> = Vec::with_capacity(faces.len());
    for f in faces {
        if !out.contains(&f) {
            out.push(f);
        }
    }
    out
}

/// The closed solid `body` grown by `distance` along its outward normals (negative: shrunk).
/// Convex edges are extended until the moved faces meet, or (`round`) rounded with `distance`
/// as the radius.
#[pyfunction]
#[pyo3(signature = (body, distance, round = false))]
fn offset_solid(
    py: Python<'_>,
    body: &Bound<'_, Body>,
    distance: f64,
    round: bool,
) -> PyResult<Body> {
    let body = body.get();
    detach(py, || {
        let r = body.resolved()?;
        let copy = r.body.copy().kernel("offset_solid")?;
        solidcore_ops::offset::offset_solid(&copy, distance, round).kernel("offset_solid")?;
        Ok(Body::from_ops(copy))
    })
}

/// The sheet `body` with every face moved `distance` along its normal.
#[pyfunction]
fn offset_sheet(py: Python<'_>, body: &Bound<'_, Body>, distance: f64) -> PyResult<Body> {
    let body = body.get();
    detach(py, || {
        let r = body.resolved()?;
        let copy = r.body.copy().kernel("offset_sheet")?;
        solidcore_ops::offset::offset_sheet(&copy, distance).kernel("offset_sheet")?;
        Ok(Body::from_ops(copy))
    })
}

/// The sheet `body` thickened into a solid by `thickness` along its normals (negative:
/// against them), or (`symmetric`) moved back by half first.
#[pyfunction]
#[pyo3(signature = (body, thickness, symmetric = false))]
fn thicken(
    py: Python<'_>,
    body: &Bound<'_, Body>,
    thickness: f64,
    symmetric: bool,
) -> PyResult<Body> {
    let body = body.get();
    detach(py, || {
        let r = body.resolved()?;
        let copy = r.body.copy().kernel("thicken")?;
        solidcore_ops::offset::thicken(&copy, thickness, symmetric).kernel("thicken")?;
        Ok(Body::from_ops(copy))
    })
}

/// The solid `body` with the faces of record indices `faces` moved `distance` along their
/// outward normals (negative: inward); the faces around them follow.
#[pyfunction]
fn offset_faces(
    py: Python<'_>,
    body: &Bound<'_, Body>,
    faces: Vec<usize>,
    distance: f64,
) -> PyResult<Body> {
    let faces = face_indices(faces);
    let body = body.get();
    detach(py, || {
        let r = body.resolved()?;
        let topo = r.topo()?;
        let (copy, order) = r.body.copy_with_order(&topo.order).kernel("offset_faces")?;
        solidcore_ops::offset::offset_faces(&copy, &order, &faces, distance)
            .kernel("offset_faces")?;
        Ok(Body::from_ops(copy))
    })
}

/// The solid `body` with the faces of record indices `faces` drafted by `angle` radians about
/// the neutral plane through `neutral_origin` with normal `neutral_normal`, leaning in along
/// `pull` (a negative angle leans them out).
#[pyfunction]
fn draft(
    py: Python<'_>,
    body: &Bound<'_, Body>,
    faces: Vec<usize>,
    neutral_origin: [f64; 3],
    neutral_normal: [f64; 3],
    pull: [f64; 3],
    angle: f64,
) -> PyResult<Body> {
    let faces = face_indices(faces);
    let body = body.get();
    detach(py, || {
        let r = body.resolved()?;
        let topo = r.topo()?;
        let (copy, order) = r.body.copy_with_order(&topo.order).kernel("draft")?;
        solidcore_ops::offset::draft(
            &copy,
            &order,
            &faces,
            neutral_origin,
            neutral_normal,
            pull,
            angle,
        )
        .kernel("draft")?;
        Ok(Body::from_ops(copy))
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(offset_solid, m)?)?;
    m.add_function(wrap_pyfunction!(offset_sheet, m)?)?;
    m.add_function(wrap_pyfunction!(thicken, m)?)?;
    m.add_function(wrap_pyfunction!(offset_faces, m)?)?;
    m.add_function(wrap_pyfunction!(draft, m)?)?;
    Ok(())
}
