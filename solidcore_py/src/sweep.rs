//! Solids from closed planar profiles: the kernel's straight extrusion
//! ([`solidcore_ops::sweep::extrude`], with its options in [`crate::solids`]), and planar faces.
//!
//! The kernel takes a profile as bounded curves: lines between two points, arcs between two
//! angles, splines over all of their knots. `extrude` hands each [`Curve`] over as the sweep
//! curves the kernel makes of it exactly ([`crate::profile`]: an ellipse or a spline cut to its
//! interval, a polyline as its segments). `planar_face` takes a [`Curve`] as the profile curve
//! it is: there ellipses, polylines and splines trimmed to part of their knots are refused with
//! `KernelGapError`.

use pyo3::prelude::*;
use solidcore_ops::datum::curve_circle;
use solidcore_ops::eval_curve::ExactCurve;
use solidcore_ops::sweep::Curve as SweepCurve;
use solidcore_record::brep::Curve as Record;

use crate::body::Body;
use crate::curve::Curve;
use crate::errors::{argument, detach, failure, gap, KResult, Kernel};

/// `curve` over `interval` as a curve of a profile ([`SweepCurve`]): a line between the points
/// of its interval's ends (evaluated by the kernel), a circle as the arc over its interval
/// (its centre and axis read by the kernel), a spline over all of its knots.
fn profile_curve(curve: &Record, interval: [f64; 2], operation: &str) -> KResult<SweepCurve> {
    let [t0, t1] = interval;
    let same = |a: f64, b: f64| (a - b).abs() <= 1e-12 * (1.0 + a.abs().max(b.abs()));
    match curve {
        Record::Line { .. } => {
            let exact = ExactCurve::new(curve).map_err(|e| failure(operation, e))?;
            let at = |t: f64| {
                exact
                    .point(t)
                    .map(|p| [p.x, p.y, p.z])
                    .ok_or_else(|| argument(operation))
            };
            Ok(SweepCurve::Line {
                start: at(t0)?,
                end: at(t1)?,
            })
        }
        Record::Circle { frame, radius } => {
            let circle = curve_circle(curve).kernel(operation)?;
            Ok(SweepCurve::Arc {
                center: circle.centre,
                axis: circle.axis,
                reference: frame.x_axis,
                radius: *radius,
                start: t0,
                end: t1,
            })
        }
        Record::Spline { knots, points }
            if knots
                .first()
                .zip(knots.last())
                .is_some_and(|(a, b)| same(*a, t0) && same(*b, t1)) =>
        {
            Ok(SweepCurve::Nurbs {
                degree: degree(knots.len(), points.len(), operation)?,
                points: points.iter().map(|p| [p[0], p[1], p[2], 1.0]).collect(),
                knots: knots.clone(),
            })
        }
        Record::RationalSpline { knots, homogeneous }
            if knots
                .first()
                .zip(knots.last())
                .is_some_and(|(a, b)| same(*a, t0) && same(*b, t1)) =>
        {
            // the record holds (x w, y w, z w, w); the profile takes (x, y, z, w)
            let points = homogeneous
                .iter()
                .map(|h| {
                    if h[3] > 0.0 {
                        Ok([h[0] / h[3], h[1] / h[3], h[2] / h[3], h[3]])
                    } else {
                        Err(argument(operation))
                    }
                })
                .collect::<KResult<Vec<_>>>()?;
            Ok(SweepCurve::Nurbs {
                degree: degree(knots.len(), homogeneous.len(), operation)?,
                points,
                knots: knots.clone(),
            })
        }
        _ => Err(gap(
            operation,
            "a profile curve that is an ellipse, polyline, intersection curve or a spline trimmed \
             to part of its knots",
        )),
    }
}

/// A spline's degree from its knot and point counts.
fn degree(knots: usize, points: usize, operation: &str) -> KResult<usize> {
    knots
        .checked_sub(points)
        .and_then(|d| d.checked_sub(1))
        .filter(|d| *d >= 1)
        .ok_or_else(|| argument(operation))
}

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
    let held = crate::profile::hold(&profile);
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
    let held: Vec<(Record, [f64; 2])> = loops
        .iter()
        .map(|c| (c.record().clone(), c.bounds()))
        .collect();
    detach(py, || {
        if held.is_empty() {
            return Err(argument("planar_face"));
        }
        let curves = held
            .iter()
            .map(|(c, i)| profile_curve(c, *i, "planar_face"))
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
