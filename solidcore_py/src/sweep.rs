//! Solids from closed planar profiles: the kernel's straight extrusion
//! ([`solidcore_ops::sweep::extrude`], with its options in [`crate::solids`]), and planar faces.
//!
//! The kernel takes a profile as bounded curves: lines between two points, arcs between two
//! angles, splines over all of their knots. `extrude` hands each [`Curve`] over as the sweep
//! curves the kernel makes of it exactly ([`crate::op_args::sweep_curves`]: an ellipse or a
//! spline cut to its interval, a polyline as its segments). `planar_face` takes each [`Curve`]
//! as one profile curve ([`crate::curve_ext::sweep_curve`]): ellipses, polylines and splines
//! trimmed to part of their knots as their exact NURBS form over the interval.

use pyo3::prelude::*;

use crate::body::Body;
use crate::curve::Curve;
use crate::curve_ext::sweep_curve;
use crate::errors::{argument, detach, KResult, Kernel};
use crate::op_args::hold;

/// The closed planar `profile` (its curves in order, end to end; outer loop and holes
/// together) extruded `distance` along `direction` into a solid. `taper` (radians, positive
/// inward) drafts the walls and `corner` (`"curvature"`, `"tangent"` or `"round"`) says how a
/// drafted profile's sharp corners close; `both` extrudes `distance` to each side; `cap=False`
/// leaves the walls as a sheet (see [`crate::solids::extrude_held`]).
#[pyfunction]
#[pyo3(signature = (profile, direction, distance, *, taper = 0.0, corner = "curvature", cap = true, both = false))]
#[allow(clippy::too_many_arguments)]
fn extrude(
    py: Python<'_>,
    profile: Vec<PyRef<'_, Curve>>,
    direction: [f64; 3],
    distance: f64,
    taper: f64,
    corner: &str,
    cap: bool,
    both: bool,
) -> PyResult<Body> {
    let corner = crate::solids::corner_of(corner)?;
    let held = hold(&profile);
    detach(py, || {
        crate::solids::extrude_held(
            &held, direction, distance, taper, corner, cap, both, "extrude",
        )
        .map(Body::from_ops)
    })
}

/// A sheet of the planar faces the closed `loops` bound (each loop's curves in order).
#[pyfunction]
fn planar_face(py: Python<'_>, loops: Vec<PyRef<'_, Curve>>) -> PyResult<Body> {
    let held = hold(&loops);
    detach(py, || {
        if held.is_empty() {
            return Err(argument("planar_face"));
        }
        let curves = held
            .iter()
            .map(|h| sweep_curve(h, "planar_face"))
            .collect::<KResult<Vec<_>>>()?;
        solidcore_ops::sweep::planar_faces(&curves)
            .kernel("planar_face")
            .map(Body::from_ops)
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(extrude, m)?)?;
    m.add_function(wrap_pyfunction!(planar_face, m)?)
}
