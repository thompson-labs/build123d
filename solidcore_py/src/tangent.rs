//! Circles of a given radius tangent to two curves (or through points), composed of kernel
//! calls: the centres of such circles lie on each curve's offsets by the radius
//! (`CompositeCurve::create_trimmed_offsets`, both sides) or on the circle of that radius about
//! each point ([`solidcore_ops::curve::circle`] on the kernel's frame of the plane), and are
//! where those cross ([`solidcore_ops::curve::crossings`]); each circle touches a curve at the
//! kernel's nearest point of the curve to its centre.
//!
//! Tangent constructions the kernel does not compose this way (circles tangent to three curves,
//! lines tangent to two curves, a centre on a curve) are not offered.

use pyo3::prelude::*;
use solidcore::curve::composite_curve::{OffsetCornerType, OffsetDirection};
use solidcore::geom::axis2_placement::Axis2Placement;
use solidcore::Vec3;
use solidcore_ops::curve as ops_curve;

use crate::curve::Curve;
use crate::curve_ext::{crossings_of, Held};
use crate::errors::{argument, detach, KResult, Kernel};
use crate::wire::{normal_of, offset_pieces};

type Point = (f64, f64, f64);

/// What a circle is tangent to (or passes through).
#[derive(Clone)]
enum Touch {
    Curve(Held),
    Point([f64; 3]),
}

/// A circle's contact with one of its constraints: the point, the parameter on the curve
/// (`None` for a point) and the side of the curve the circle lies on (`"left"` or `"right"`
/// seen down the normal, `"point"` for a point).
type Contact = (Point, Option<f64>, &'static str);

/// One solution: the centre and the contacts with the first and the second constraint.
type Solution = (Point, Contact, Contact);

fn tup(p: [f64; 3]) -> Point {
    (p[0], p[1], p[2])
}

fn touch_of(obj: &Bound<'_, PyAny>) -> PyResult<Touch> {
    if let Ok(c) = obj.cast::<Curve>() {
        let c = c.get();
        return Ok(Touch::Curve((c.record().clone(), c.bounds())));
    }
    let p: [f64; 3] = obj.extract()?;
    Ok(Touch::Point(p))
}

/// The loci of the centres of circles of radius `r` touching `t`, in the plane square to
/// `n`: each side's offset pieces of a curve, or the circle about a point, with the side.
fn loci(t: &Touch, r: f64, n: [f64; 3], tol: f64) -> KResult<Vec<(Held, &'static str)>> {
    const OP: &str = "tangent_circles";
    match t {
        Touch::Curve(h) => {
            let mut out = Vec::new();
            for (side, name) in [
                (OffsetDirection::LeftHandSide, "left"),
                (OffsetDirection::RightHandSide, "right"),
            ] {
                // a side with no offset left (a bend tighter than the radius) has no centres
                if let Ok(pieces) = offset_pieces(
                    std::slice::from_ref(h),
                    false,
                    n,
                    r,
                    side,
                    OffsetCornerType::FilletCorner,
                    tol,
                    OP,
                ) {
                    out.extend(pieces.into_iter().map(|p| (p, name)));
                }
            }
            Ok(out)
        }
        Touch::Point(p) => {
            // the kernel's in-plane axis of the plane square to n
            let frame = Axis2Placement::from_plane(Vec3::new(n[0], n[1], n[2]), 0.0);
            let x = frame.x_axis();
            let c = ops_curve::circle(*p, n, [x.x, x.y, x.z], r).kernel(OP)?;
            Ok(vec![((c, [0.0, 1.0]), "point")])
        }
    }
}

fn contact(t: &Touch, centre: [f64; 3], side: &'static str) -> KResult<Contact> {
    const OP: &str = "tangent_circles";
    match t {
        Touch::Point(p) => Ok((tup(*p), None, "point")),
        Touch::Curve((c, iv)) => {
            let f = ops_curve::closest_point_over(c, *iv, centre, 1e-9)
                .kernel(OP)?
                .ok_or_else(|| argument(OP))?;
            Ok((tup(f.point), Some(f.parameter), side))
        }
    }
}

/// The circles of `radius` tangent to `a` and `b` (each a `Curve`, or a point the circle
/// passes through), in the plane square to `normal` (or the kernel's plane of the curves):
/// `(normal, solutions)`, each solution `(centre, contact with a, contact with b)`, a contact
/// `(point, parameter on the curve or None, side)` with the side of the curve's direction the
/// circle lies on (`"left"` or `"right"` seen down the normal, `"point"` for a point).
#[pyfunction]
#[pyo3(signature = (a, b, radius, normal = None, tolerance = 1e-7))]
fn tangent_circles(
    py: Python<'_>,
    a: &Bound<'_, PyAny>,
    b: &Bound<'_, PyAny>,
    radius: f64,
    normal: Option<[f64; 3]>,
    tolerance: f64,
) -> PyResult<(Point, Vec<Solution>)> {
    const OP: &str = "tangent_circles";
    let (ta, tb) = (touch_of(a)?, touch_of(b)?);
    detach(py, || {
        if !(radius.is_finite() && radius > 0.0) {
            return Err(argument(OP));
        }
        let curves: Vec<Held> = [&ta, &tb]
            .into_iter()
            .filter_map(|t| match t {
                Touch::Curve(h) => Some(h.clone()),
                Touch::Point(_) => None,
            })
            .collect();
        let n = match (normal, curves.is_empty()) {
            (Some(n), _) => n,
            (None, false) => normal_of(&curves, None, OP)?,
            (None, true) => return Err(argument(OP)),
        };
        let tol = tolerance.max(1e-9);
        let (la, lb) = (loci(&ta, radius, n, tol)?, loci(&tb, radius, n, tol)?);
        let mut out: Vec<Solution> = Vec::new();
        for (pa, sa) in &la {
            for (pb, sb) in &lb {
                for (_, _, p) in crossings_of(pa, pb, None, tol)? {
                    let centre = [p.0, p.1, p.2];
                    // the same centre found from two pieces where they meet
                    if out.iter().any(|s| {
                        crate::curve_ext::distance([s.0 .0, s.0 .1, s.0 .2], centre) <= tol
                    }) {
                        continue;
                    }
                    out.push((p, contact(&ta, centre, sa)?, contact(&tb, centre, sb)?));
                }
            }
        }
        Ok((tup(n), out))
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(tangent_circles, m)?)
}
