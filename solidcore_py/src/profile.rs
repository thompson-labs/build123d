//! Shared arguments of the solid-making operations: profiles given as `Curve` values, and the
//! record indices of sub-shape views.
//!
//! A profile is a sequence of free curves. Each is handed to the kernel as the sweep curves it
//! is, exactly ([`SweepCurve::from_record`]): a line between its interval's ends, a circle as
//! the arc over its interval, an ellipse, spline or rational spline as one NURBS cut to its
//! interval, a polyline as a line per segment. Only a traced intersection curve has no exact
//! sweep curve and is refused.

use pyo3::prelude::*;
use solidcore_ops::sweep::Curve as SweepCurve;
use solidcore_record::brep::Curve as Record;

use crate::body::Body;
use crate::curve::Curve;
use crate::errors::{value_error, KResult, Kernel};

/// A curve as held for work with the interpreter released: the record curve and its interval.
pub(crate) type Held = (Record, [f64; 2]);

/// The curves of a profile, held.
pub(crate) fn hold(curves: &[PyRef<'_, Curve>]) -> Vec<Held> {
    curves
        .iter()
        .map(|c| (c.record().clone(), c.bounds()))
        .collect()
}

/// Held curves as the kernel's sweep curves, in order.
pub(crate) fn sweep_curves(held: &[Held], operation: &str) -> KResult<Vec<SweepCurve>> {
    let mut out = Vec::with_capacity(held.len());
    for (curve, interval) in held {
        out.extend(SweepCurve::from_record(curve, *interval).kernel(operation)?);
    }
    Ok(out)
}

/// The record index of each of `views` (faces, edges or vertices), checking that every one is
/// a view of `body`; repeated ones once, in first-seen order.
pub(crate) fn view_indices(
    body: &Bound<'_, Body>,
    views: &[Bound<'_, PyAny>],
    operation: &str,
) -> PyResult<Vec<usize>> {
    let mut out: Vec<usize> = Vec::with_capacity(views.len());
    for v in views {
        let owner = v.getattr("body")?;
        if !owner.is(body) {
            return Err(value_error(format!(
                "{operation}: every sub-shape must belong to the body it is applied to"
            )));
        }
        let i: usize = v.getattr("index")?.extract()?;
        if !out.contains(&i) {
            out.push(i);
        }
    }
    Ok(out)
}

/// The record index of one view of `body`.
pub(crate) fn view_index(
    body: &Bound<'_, Body>,
    view: &Bound<'_, PyAny>,
    operation: &str,
) -> PyResult<usize> {
    let owner = view.getattr("body")?;
    if !owner.is(body) {
        return Err(value_error(format!(
            "{operation}: the sub-shape must belong to the body it is applied to"
        )));
    }
    view.getattr("index")?.extract()
}
