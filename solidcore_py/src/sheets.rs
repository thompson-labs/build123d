//! Sheets turned over: the same faces with their normals the other way.

use pyo3::prelude::*;

use crate::body::{Body, Resolved};
use crate::errors::{detach, Kernel};

/// `body`, a sheet, turned over ([`solidcore_ops::Body::turn_over`]): each face's normal the
/// other way (its surface's u and v swapped), the same edges, the placement kept. Returns
/// `(sheet, edges)`: for each record edge of `body`, its index in the turned sheet, as the
/// record numbers edges by a walk that a turned face's loops take the other way round. A body
/// with a closed shell is refused.
#[pyfunction]
fn reverse_sheet(py: Python<'_>, body: Py<Body>) -> PyResult<(Body, Vec<u32>)> {
    const OP: &str = "reverse_sheet";
    detach(py, || {
        let b = body.get();
        let base = b.base();
        let copy = base.copy(OP)?;
        let (_, order) = copy.to_record().kernel(OP)?;
        let turned = copy.turn_over(&order).kernel(OP)?;
        Ok((
            Body::placed(Resolved::new(copy), b.placement_matrix()),
            turned.edges,
        ))
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(reverse_sheet, m)?)
}
