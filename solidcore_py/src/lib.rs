//! Python bindings to the solidcore B-rep kernel.
//!
//! The Python API is small and explicit: immutable bodies with lazy placement, primitives,
//! booleans, sub-shape views with adjacency, measures, validity, recognised surface and curve
//! types, tessellation, STEP and native `.smb` exchange, and fillet, chamfer and shell. Kernel
//! failures are raised as exceptions that carry the kernel's description of them as data
//! (`solidcore_py._errors`). Every kernel call runs with the interpreter released: the kernel's
//! session runs calls on different bodies at once, each on a kernel of its own.

use pyo3::prelude::*;

mod body;
mod curve;
// curves, wires and planar profiles
mod curve_ext;
mod profile;
mod tangent;
mod wire;
mod errors;
mod geomtype;
mod mesh;
mod place;
mod step;
mod sweep;
mod topology;

// Files and exchange
mod assembly;
mod dxf;
mod hlr;
mod meshing;
mod offset;
mod persist;

/// The solidcore commit this binding is built against.
const SOLIDCORE_REVISION: &str = "a9c4f93bac9a09b7b94494b8a0db81f254e613d8";

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("SOLIDCORE_REVISION", SOLIDCORE_REVISION)?;
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    body::register(m)?;
    topology::register(m)?;
    curve::register(m)?;
    geomtype::register(m)?;
    mesh::register(m)?;
    step::register(m)?;
    sweep::register(m)?;
    // Files and exchange
    assembly::register(m)?;
    meshing::register(m)?;
    hlr::register(m)?;
    persist::register(m)?;
    dxf::register(m)?;
    // curves, wires and planar profiles
    wire::register(m)?;
    profile::register(m)?;
    tangent::register(m)?;
    offset::register(m)?;
    Ok(())
}
