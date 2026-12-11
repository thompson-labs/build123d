//! The kernel's opt-in fixes: corrections of defects of the kernel's upstream behaviour, each
//! off by default in the kernel and named by its `UpstreamFixes` flag.
//!
//! The binding turns every one on when it is loaded, as the kernel's own application does, so
//! that, for example, a circular arc extruded square to its plane is a cylinder and a chamfer
//! round a circle is a cone. The setting is the session's, for every call from every thread.

use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use solidcore::kernel::UpstreamFixes;
use solidcore_ops::session::{self, FixesRefused};

/// Every fix the kernel has, by name, sorted.
#[pyfunction]
fn fix_names() -> Vec<&'static str> {
    UpstreamFixes::NAMES.to_vec()
}

/// The fixes the kernel runs with now, by name, sorted.
#[pyfunction]
fn fixes() -> Vec<&'static str> {
    session::fixes()
}

/// Runs the kernel with exactly the fixes named (every other one off), from the next call on,
/// for calls from every thread. Nothing changes if a name is unknown (`ValueError`).
#[pyfunction]
fn set_fixes(names: Vec<String>) -> PyResult<()> {
    session::set_fixes(names.iter().map(String::as_str)).map_err(|e| match e {
        FixesRefused::Unknown(_) => PyValueError::new_err(e.to_string()),
        FixesRefused::Reentered => PyRuntimeError::new_err(e.to_string()),
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    // every fix on unless the package names others when it loads (solidcore_py/__init__.py)
    session::set_fixes(UpstreamFixes::NAMES.iter().copied())
        .map_err(|e| PyRuntimeError::new_err(e.to_string()))?;
    m.add_function(wrap_pyfunction!(fix_names, m)?)?;
    m.add_function(wrap_pyfunction!(fixes, m)?)?;
    m.add_function(wrap_pyfunction!(set_fixes, m)?)
}
