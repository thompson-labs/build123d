//! Pickling: a body as its shared kernel body's native `.smb` bytes and its pending placement,
//! and a free curve as its record and interval in compact JSON.
//!
//! A placed body is pickled unplaced, with its placement beside it, so unpickling gives a body
//! with the same lazy placement (and an instance is not resolved to be pickled).

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyTuple};
use solidcore_ops::eval_curve::ExactCurve;
use solidcore_record::brep::Curve as Record;

use crate::body::{Body, Resolved};
use crate::curve::Curve;
use crate::errors::{detach, failure, record, Kernel};
use crate::place;

/// The first byte of a pickled curve: the layout that follows.
const CURVE_FORMAT: u8 = 1;

/// `(restore, (data, placement))` for pickle: the shared kernel body's binary `.smb` bytes and
/// the pending placement (`None` for none).
pub(crate) fn reduce_body<'py>(
    slf: &Bound<'py, Body>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyTuple>)> {
    let py = slf.py();
    let body = slf.get();
    let base = Arc::clone(body.base());
    let data = detach(py, || base.body.to_smb(false).kernel("pickle"))?;
    let placement = body.placement_matrix().as_ref().map(place::to_python);
    let restore = py.import("solidcore_py._core")?.getattr("_restore_body")?;
    let args = (PyBytes::new(py, &data), placement).into_pyobject(py)?;
    Ok((restore, args))
}

/// A body from its pickled `.smb` bytes and pending placement.
#[pyfunction]
#[pyo3(signature = (data, placement = None))]
fn _restore_body(
    py: Python<'_>,
    data: Vec<u8>,
    placement: Option<[[f64; 4]; 4]>,
) -> PyResult<Body> {
    let base = detach(py, || {
        solidcore_ops::Body::from_smb(data, false).kernel("unpickle")
    })?;
    Ok(Body::placed(
        Resolved::new(base),
        placement.map(place::from_python),
    ))
}

/// The curve as compact bytes: a format byte, then its record and interval as JSON.
#[pyfunction]
fn curve_to_bytes<'py>(py: Python<'py>, curve: PyRef<'py, Curve>) -> PyResult<Bound<'py, PyBytes>> {
    let c: &Curve = &curve;
    let bytes = detach(py, || {
        let mut out = vec![CURVE_FORMAT];
        serde_json::to_writer(&mut out, &(c.record(), c.bounds()))
            .map_err(|e| record("curve_to_bytes", e.to_string()))?;
        Ok(out)
    })?;
    Ok(PyBytes::new(py, &bytes))
}

/// A curve from the bytes `curve_to_bytes` gives.
#[pyfunction]
fn curve_from_bytes(py: Python<'_>, data: Vec<u8>) -> PyResult<Curve> {
    detach(py, || {
        let Some((&CURVE_FORMAT, rest)) = data.split_first() else {
            return Err(record(
                "curve_from_bytes",
                "not a pickled curve of a format this version reads".into(),
            ));
        };
        let (curve, interval): (Record, [f64; 2]) =
            serde_json::from_slice(rest).map_err(|e| record("curve_from_bytes", e.to_string()))?;
        ExactCurve::new(&curve).map_err(|e| failure("curve_from_bytes", e))?;
        Ok(Curve::new(curve, interval))
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(_restore_body, m)?)?;
    m.add_function(wrap_pyfunction!(curve_to_bytes, m)?)?;
    m.add_function(wrap_pyfunction!(curve_from_bytes, m)?)
}
