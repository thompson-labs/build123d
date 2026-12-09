//! Sewing, healing and cleaning bodies, and the contact queries between two bodies: the
//! kernel's [`solidcore_ops::stitch`], [`solidcore_ops::heal`] and [`solidcore_ops::contact`].

use pyo3::prelude::*;
use pyo3::types::PyDict;
use solidcore_ops::{heal, stitch};

use crate::body::Body;
use crate::errors::{detach, KResult, Kernel};

fn copies(bodies: &[&Body], operation: &str) -> KResult<Vec<solidcore_ops::Body>> {
    bodies
        .iter()
        .map(|b| b.resolved()?.copy(operation))
        .collect()
}

/// The faces of `bodies` (sheets or solids) gathered and sewn along the edges and vertices
/// that coincide within `tolerance`, then oriented: `(body, closed, open_edges)`, `closed` when
/// the result is a closed solid, `open_edges` the record indices of its edges used by one face.
#[pyfunction]
#[pyo3(signature = (bodies, tolerance = 1e-6))]
fn sew(
    py: Python<'_>,
    bodies: Vec<PyRef<'_, Body>>,
    tolerance: f64,
) -> PyResult<(Body, bool, Vec<usize>)> {
    let all: Vec<&Body> = bodies.iter().map(|b| &**b).collect();
    detach(py, || {
        let held = copies(&all, "sew")?;
        let refs: Vec<&solidcore_ops::Body> = held.iter().collect();
        let sewn = stitch::sew(&refs, tolerance).kernel("sew")?;
        Ok((Body::from_ops(sewn.body), sewn.closed, sewn.open_edges))
    })
}

/// Copies of `bodies` put in one body, unsewn (a compound of their faces and solids).
#[pyfunction]
fn gather(py: Python<'_>, bodies: Vec<PyRef<'_, Body>>) -> PyResult<Body> {
    let all: Vec<&Body> = bodies.iter().map(|b| &**b).collect();
    detach(py, || {
        let held = copies(&all, "gather")?;
        let refs: Vec<&solidcore_ops::Body> = held.iter().collect();
        stitch::gather(&refs).kernel("gather").map(Body::from_ops)
    })
}

/// `body`'s faces sewn where they coincide within `tolerance` and oriented: a closed shell
/// becomes a solid. `(body, closed)`.
#[pyfunction]
#[pyo3(signature = (body, tolerance = 1e-6))]
fn stitch_faces(py: Python<'_>, body: PyRef<'_, Body>, tolerance: f64) -> PyResult<(Body, bool)> {
    let body: &Body = &body;
    detach(py, || {
        let copy = body.resolved()?.copy("stitch")?;
        let (out, closed) = stitch::stitch(copy, tolerance).kernel("stitch")?;
        Ok((Body::from_ops(out), closed))
    })
}

/// The record indices of `body`'s edges used by one face only (where a sewing left it open).
#[pyfunction]
fn open_edges(py: Python<'_>, body: PyRef<'_, Body>) -> PyResult<Vec<usize>> {
    let body: &Body = &body;
    detach(py, || {
        let copy = body.resolved()?.copy("open_edges")?;
        stitch::open_edges(&copy).kernel("open_edges")
    })
}

/// `body` with faces on one surface merged across the edges between them (the kernel decides
/// every edge), a solid proved valid and facing out.
#[pyfunction]
fn merge_faces(py: Python<'_>, body: PyRef<'_, Body>) -> PyResult<Body> {
    let body: &Body = &body;
    detach(py, || {
        let r = body.resolved()?;
        let topo = r.topo()?;
        let (copy, order) = r.body.copy_with_order(&topo.order).kernel("merge_faces")?;
        stitch::merge_faces(copy, &order, &[])
            .kernel("merge_faces")
            .map(Body::from_ops)
    })
}

/// `body` healed of tolerance-scale defects (over-wide tolerances tightened, short edges
/// squeezed, slivers collapsed) and, with `max_gap`, of gaps between edges and faces up to it:
/// `(body, report)`. The body comes back as it was where nothing healed or the healed copy is
/// not better by the kernel's full check; `report["kept"]` says whether each step's copy was
/// kept.
#[pyfunction]
#[pyo3(signature = (body, max_gap = None))]
fn heal_body<'py>(
    py: Python<'py>,
    body: PyRef<'py, Body>,
    max_gap: Option<f64>,
) -> PyResult<(Body, Bound<'py, PyDict>)> {
    let body: &Body = &body;
    let (out, tol, gaps) = detach(py, || {
        let r = body.resolved()?;
        let topo = r.topo()?;
        let (healed, tol) = heal::heal_tolerance_defects(&r.body, &topo.order).kernel("heal")?;
        let mut current = match healed {
            Some(h) => h.body,
            None => r.copy("heal")?,
        };
        let mut gaps = None;
        if let Some(g) = max_gap {
            let (_, order) = current.to_record().kernel("heal")?;
            let (healed, report) = heal::repair_bad_gaps(&current, &order, g).kernel("heal")?;
            if let Some(h) = healed {
                current = h.body;
            }
            gaps = Some(report);
        }
        Ok((Body::from_ops(current), tol, gaps))
    })?;
    let d = PyDict::new(py);
    d.set_item("kept", tol.kept)?;
    d.set_item("tightened_edges", tol.tightened_edges)?;
    d.set_item("tightened_vertices", tol.tightened_vertices)?;
    d.set_item("squeezed_edges", tol.squeezed_edges)?;
    d.set_item("collapsed_faces", tol.collapsed_faces)?;
    d.set_item("folded_hairpins", tol.folded_hairpins)?;
    d.set_item("rebuilt_trims", tol.rebuilt_trims)?;
    d.set_item("cut_pieces", tol.cut_pieces)?;
    d.set_item("largest_bound", tol.largest_bound)?;
    d.set_item("refused", tol.refused)?;
    d.set_item("why_not", tol.why_not)?;
    if let Some(g) = gaps {
        let gd = PyDict::new(py);
        gd.set_item("kept", g.kept)?;
        gd.set_item("moved_vertices", g.moved_vertices)?;
        gd.set_item("grown_edges", g.grown_edges)?;
        gd.set_item("grown_vertices", g.grown_vertices)?;
        gd.set_item("snapped_edges", g.snapped_edges)?;
        gd.set_item("rebuilt_trims", g.rebuilt_trims)?;
        gd.set_item("largest_gap", g.largest_gap)?;
        d.set_item("gaps", gd)?;
    }
    Ok((out, d))
}

/// The distance between the boundaries of `body` and `other`, bracketed by the kernel to at
/// most `width` (relative above 1, absolute below): `(lower, upper, witness)`, `witness` a
/// point on each body `upper` apart where one is known.
#[pyfunction]
#[pyo3(signature = (body, other, width = 1e-6))]
#[allow(clippy::type_complexity)]
fn boundary_distance(
    py: Python<'_>,
    body: PyRef<'_, Body>,
    other: PyRef<'_, Body>,
    width: f64,
) -> PyResult<(f64, f64, Option<([f64; 3], [f64; 3])>)> {
    let (a, b): (&Body, &Body) = (&body, &other);
    detach(py, || {
        let (ra, rb) = (a.resolved()?, b.resolved()?);
        let g = ra
            .body
            .boundary_distance(&rb.body, width)
            .kernel("boundary_distance")?;
        Ok((g.lower, g.upper, g.witness.map(|[p, q]| (p, q))))
    })
}

/// Whether `body` and `other` meet: share material or have boundaries within `tolerance`.
/// Raises `KernelRefusalError` where the kernel's bracket does not decide it.
#[pyfunction]
#[pyo3(signature = (body, other, tolerance = 1e-6))]
fn meets(
    py: Python<'_>,
    body: PyRef<'_, Body>,
    other: PyRef<'_, Body>,
    tolerance: f64,
) -> PyResult<bool> {
    let (a, b): (&Body, &Body) = (&body, &other);
    detach(py, || {
        let (ra, rb) = (a.resolved()?, b.resolved()?);
        ra.body.meets(&rb.body, tolerance).kernel("meets")
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(sew, m)?)?;
    m.add_function(wrap_pyfunction!(gather, m)?)?;
    m.add_function(wrap_pyfunction!(stitch_faces, m)?)?;
    m.add_function(wrap_pyfunction!(open_edges, m)?)?;
    m.add_function(wrap_pyfunction!(merge_faces, m)?)?;
    m.add_function(wrap_pyfunction!(heal_body, m)?)?;
    m.add_function(wrap_pyfunction!(boundary_distance, m)?)?;
    m.add_function(wrap_pyfunction!(meets, m)?)?;
    Ok(())
}
