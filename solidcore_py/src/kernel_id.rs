//! A body's kernel identity as a number, for keys that must survive moving the body.

use std::sync::Arc;

use pyo3::prelude::*;

use crate::body::Body;

#[pymethods]
impl Body {
    /// A number naming the kernel body this body places: the same for a body and every moved
    /// copy of it (the bodies [`Body::shares_kernel_body`] relates), different for bodies alive
    /// at the same time that do not share one. Meant for hashing; a number may be reused once
    /// every body sharing its kernel body is gone.
    #[getter]
    fn kernel_id(&self) -> usize {
        Arc::as_ptr(self.base()) as usize
    }
}
