//! `Wire`: an ordered chain of free curves, each running on from the end of the one before.
//!
//! The kernel's record has wire shells but its conversion takes none, so a free wire is held
//! here as its curves, each a record curve over an interval, turned (by [`reversed_record`]) so
//! the chain runs head to tail. Every point, length, offset, crossing and nearest point is the
//! kernel's; the chain decides only which curve comes next and compares the kernel's numbers.
//!
//! - Offsets in a plane ([`Wire::offset_2d`]) are the kernel's simultaneous offset of the chain
//!   as one composite curve (`CompositeCurve::create_trimmed_offsets`: round, extended or
//!   chamfered corners, the self-crossing loops trimmed off), its pieces chained again.
//! - A corner fillet ([`Wire::fillet_2d`]) is composed of kernel calls: the two curves at the
//!   corner are each offset by the radius to both sides, the side whose offsets cross gives the
//!   centre ([`solidcore_ops::curve::crossings`]), the kernel's nearest points of the two curves
//!   to the centre are where the arc ([`solidcore_ops::curve::arc_about`]) meets them, and the
//!   curves are trimmed there. A corner chamfer ([`Wire::chamfer_2d`]) takes the kernel's points
//!   at the two arc lengths from the corner ([`solidcore_ops::curve::point_at_arc_length`]).

use pyo3::prelude::*;
use solidcore::curve::composite_curve::{
    CompositeCurve, OffsetCornerType, OffsetDirection, OffsetParams,
};
use solidcore::Vec3;
use solidcore_ops::curve as ops_curve;
use solidcore_ops::session::run;
use solidcore_ops::Error;
use solidcore_record::brep::Curve as Record;

use crate::curve::Curve;
use crate::curve_ext::{
    bounded, checked, crossings_of, curve_box, distance, ends_of, kernel_curve, nurbs_over,
    own_range, reversed_record, sweep_curve, Held,
};
use crate::errors::{argument, detach, failure, KResult, Kernel};

type Point = (f64, f64, f64);

fn tup(p: [f64; 3]) -> Point {
    (p[0], p[1], p[2])
}

pub(crate) fn refused(operation: &'static str, reason: &'static str) -> crate::errors::Failure {
    failure(operation, Error::Refused { operation, reason })
}

/// An ordered chain of curves, each starting where the one before ends.
#[pyclass(frozen, module = "solidcore_py")]
pub struct Wire {
    curves: Vec<Held>,
    closed: bool,
    tolerance: f64,
}

impl Wire {
    pub(crate) fn held(&self) -> &[Held] {
        &self.curves
    }

    pub(crate) fn closed(&self) -> bool {
        self.closed
    }

    fn make(curves: Vec<Held>, tolerance: f64, operation: &str) -> KResult<Wire> {
        if curves.is_empty() {
            return Err(argument(operation));
        }
        let closed = match (curves.first(), curves.last()) {
            (Some(first), Some(last)) => {
                let a = ends_of(first, operation)?;
                let b = ends_of(last, operation)?;
                distance(b[1], a[0]) <= tolerance
            }
            _ => false,
        };
        Ok(Wire {
            curves,
            closed,
            tolerance,
        })
    }
}

/// `curves` in the order given, each turned to run on from the one before (the first turned
/// too when its start, not its end, meets the second): refused where a curve does not meet the
/// one before within `tolerance`.
fn chain_in_order(curves: Vec<Held>, tolerance: f64) -> KResult<Vec<Held>> {
    const OP: &str = "wire";
    let mut out: Vec<Held> = Vec::with_capacity(curves.len());
    let ends: Vec<[[f64; 3]; 2]> = curves
        .iter()
        .map(|c| ends_of(c, OP))
        .collect::<KResult<_>>()?;
    for (i, c) in curves.into_iter().enumerate() {
        let [s, e] = ends[i];
        if i == 0 {
            let turn = ends.get(1).is_some_and(|[s1, e1]| {
                let at_end = distance(e, *s1).min(distance(e, *e1));
                let at_start = distance(s, *s1).min(distance(s, *e1));
                at_end > tolerance && at_start <= tolerance
            });
            out.push(if turn { reversed_record(&c, OP)? } else { c });
            continue;
        }
        let Some(prev) = out.last() else {
            return Err(argument(OP));
        };
        let p = ends_of(prev, OP)?[1];
        if distance(p, s) <= tolerance {
            out.push(c);
        } else if distance(p, e) <= tolerance {
            out.push(reversed_record(&c, OP)?);
        } else {
            return Err(refused(OP, "a curve does not meet the one before it"));
        }
    }
    Ok(out)
}

/// `curves` sorted into chains: from the first unused curve, the curve whose end lies nearest
/// the chain's end (within `tolerance`) is added after it, else the one nearest its start before
/// it, each turned to run on; a chain ends where no curve meets either end.
fn chains(curves: Vec<Held>, tolerance: f64) -> KResult<Vec<Vec<Held>>> {
    const OP: &str = "wire";
    let mut left: Vec<(Held, [[f64; 3]; 2])> = curves
        .into_iter()
        .map(|c| {
            let e = ends_of(&c, OP)?;
            Ok((c, e))
        })
        .collect::<KResult<_>>()?;
    let mut out = Vec::new();
    while !left.is_empty() {
        let (first, fe) = left.remove(0);
        let mut chain = std::collections::VecDeque::from([first]);
        let (mut head, mut tail) = (fe[0], fe[1]);
        loop {
            // nearest end to the tail, then to the head
            let mut best: Option<(usize, bool, bool, f64)> = None; // (index, at tail, reverse, d)
            for (i, (_, [s, e])) in left.iter().enumerate() {
                for (at_tail, reverse, d) in [
                    (true, false, distance(tail, *s)),
                    (true, true, distance(tail, *e)),
                    (false, false, distance(head, *e)),
                    (false, true, distance(head, *s)),
                ] {
                    if d <= tolerance && best.is_none_or(|b| d < b.3) {
                        best = Some((i, at_tail, reverse, d));
                    }
                }
            }
            let Some((i, at_tail, reverse, _)) = best else {
                break;
            };
            let (c, [s, e]) = left.remove(i);
            let c = if reverse { reversed_record(&c, OP)? } else { c };
            let (s, e) = if reverse { (e, s) } else { (s, e) };
            if at_tail {
                chain.push_back(c);
                tail = e;
            } else {
                chain.push_front(c);
                head = s;
            }
        }
        out.push(chain.into_iter().collect());
    }
    Ok(out)
}

/// The kernel's simultaneous offset of `curves` (one composite, closed or not) by `distance` in
/// the plane square to `normal`, to `side`, corners as `corner` says: the offset pieces, each
/// the kernel's record of it over its own range.
#[allow(clippy::too_many_arguments)]
pub(crate) fn offset_pieces(
    curves: &[Held],
    closed: bool,
    normal: [f64; 3],
    distance: f64,
    side: OffsetDirection,
    corner: OffsetCornerType,
    tolerance: f64,
    operation: &'static str,
) -> KResult<Vec<Held>> {
    if !(distance.is_finite() && distance > 0.0 && tolerance.is_finite() && tolerance > 0.0) {
        return Err(argument(operation));
    }
    let records = curves
        .iter()
        .map(|(c, iv)| {
            solidcore_convert::curve(c)
                .map(|e| (e, *iv))
                .map_err(|_| argument(operation))
        })
        .collect::<KResult<Vec<_>>>()?;
    let params = OffsetParams {
        xsect_tol_3d: tolerance,
        approx_tol_3d: tolerance,
        plane_normal: Vec3::new(normal[0], normal[1], normal[2]),
        corner,
        trim_results: true,
        offset_distance: distance,
        match_parameterization: false,
    };
    let made = run(operation, |k| {
        let mut kc = Vec::with_capacity(records.len());
        for (ec, iv) in &records {
            kc.push(kernel_curve(k, ec, *iv)?.0);
        }
        let composite = CompositeCurve::with_curves(3, kc, closed, None, None)?;
        let pieces = composite.create_trimmed_offsets(k, side, &params)?;
        let mut out = Vec::with_capacity(pieces.len());
        for p in &pieces {
            let back = solidcore::curve::from_parameters::record_of(
                k,
                &p.curve,
                &p.curve.natural_interval(),
            )?;
            out.push((back.curve, back.nurbs, back.interval));
        }
        Ok(Some(out))
    })
    .kernel(operation)?
    .ok_or_else(|| argument(operation))?;
    if made.is_empty() {
        return Err(failure(operation, Error::Empty));
    }
    made.into_iter()
        .map(|(c, nurbs, iv)| {
            // a conic comes back as its label over its interval; keep that
            let c = solidcore_convert::record_curve(c).map_err(|_| argument(operation))?;
            let _ = nurbs;
            let iv = match &c {
                Record::Circle { .. } | Record::Ellipse { .. } | Record::Line { .. } => iv,
                other => own_range(other).ok_or_else(|| argument(operation))?,
            };
            let held = checked(c, iv, operation)?;
            Ok((held.record().clone(), held.bounds()))
        })
        .collect()
}

/// The plane normal of `curves`: `normal` when given, else the kernel's certified plane of the
/// curves.
pub(crate) fn normal_of(
    curves: &[Held],
    normal: Option<[f64; 3]>,
    operation: &'static str,
) -> KResult<[f64; 3]> {
    if let Some(n) = normal {
        return Ok(n);
    }
    let records = curves
        .iter()
        .map(|h| bounded(h, operation))
        .collect::<KResult<Vec<_>>>()?;
    match solidcore_ops::curve_plane::plane_of(&records).kernel(operation)? {
        Some(p) => Ok(p.normal),
        None => Err(failure(
            operation,
            Error::Unsupported("curves in no one plane: give the plane's normal"),
        )),
    }
}

fn wire_of(curves: Vec<Held>, tolerance: f64, operation: &str) -> KResult<Wire> {
    Wire::make(curves, tolerance, operation)
}

#[pymethods]
impl Wire {
    /// The chain of `curves`. In the order given unless `sequence`, each turned to run on from
    /// the one before; with `sequence` they are first sorted into one chain by their nearest
    /// ends. Ends meet within `tolerance`, or the wire is refused.
    #[new]
    #[pyo3(signature = (curves, tolerance = 1e-6, sequence = false))]
    fn new(
        py: Python<'_>,
        curves: Vec<PyRef<'_, Curve>>,
        tolerance: f64,
        sequence: bool,
    ) -> PyResult<Wire> {
        let held: Vec<Held> = curves
            .iter()
            .map(|c| (c.record().clone(), c.bounds()))
            .collect();
        detach(py, || {
            if held.is_empty() || !(tolerance.is_finite() && tolerance >= 0.0) {
                return Err(argument("wire"));
            }
            let chain = if sequence {
                let mut all = chains(held, tolerance)?;
                if all.len() != 1 {
                    return Err(refused("wire", "the curves do not make one chain"));
                }
                all.remove(0)
            } else {
                chain_in_order(held, tolerance)?
            };
            Wire::make(chain, tolerance, "wire")
        })
    }

    /// The curves sorted into as many chains as they make (see [`Wire::new`] with
    /// `sequence`), one wire each.
    #[staticmethod]
    #[pyo3(signature = (curves, tolerance = 1e-6))]
    fn chains(
        py: Python<'_>,
        curves: Vec<PyRef<'_, Curve>>,
        tolerance: f64,
    ) -> PyResult<Vec<Wire>> {
        let held: Vec<Held> = curves
            .iter()
            .map(|c| (c.record().clone(), c.bounds()))
            .collect();
        detach(py, || {
            chains(held, tolerance)?
                .into_iter()
                .map(|c| Wire::make(c, tolerance, "chains"))
                .collect()
        })
    }

    /// The chain of line segments through `points`, back to the first when `close`.
    #[staticmethod]
    #[pyo3(signature = (points, close = true))]
    fn polygon(py: Python<'_>, points: Vec<[f64; 3]>, close: bool) -> PyResult<Wire> {
        detach(py, || {
            if points.len() < 2 {
                return Err(argument("polygon"));
            }
            let mut pts = points.clone();
            if close && points.len() > 2 && points.first() != points.last() {
                pts.push(points[0]);
            }
            let curves = pts
                .windows(2)
                .map(|w| {
                    let c = checked(
                        Record::Line {
                            start: w[0],
                            end: w[1],
                        },
                        [0.0, 1.0],
                        "polygon",
                    )?;
                    Ok((c.record().clone(), c.bounds()))
                })
                .collect::<KResult<Vec<_>>>()?;
            Wire::make(curves, 1e-9, "polygon")
        })
    }

    /// The curves in order, each running on from the one before.
    #[getter]
    fn curves(&self) -> Vec<Curve> {
        self.curves
            .iter()
            .map(|(c, iv)| Curve::new(c.clone(), *iv))
            .collect()
    }

    /// Whether the last curve ends where the first starts (within the wire's tolerance).
    #[getter]
    fn is_closed(&self) -> bool {
        self.closed
    }

    /// The tolerance within which the curves' ends meet.
    #[getter]
    fn tolerance(&self) -> f64 {
        self.tolerance
    }

    fn __len__(&self) -> usize {
        self.curves.len()
    }

    /// The first curve's start.
    #[getter]
    fn start_point(&self, py: Python<'_>) -> PyResult<Point> {
        let first = self.curves.first().cloned();
        detach(py, || {
            let c = first.ok_or_else(|| argument("start_point"))?;
            Ok(tup(ends_of(&c, "start_point")?[0]))
        })
    }

    /// The last curve's end.
    #[getter]
    fn end_point(&self, py: Python<'_>) -> PyResult<Point> {
        let last = self.curves.last().cloned();
        detach(py, || {
            let c = last.ok_or_else(|| argument("end_point"))?;
            Ok(tup(ends_of(&c, "end_point")?[1]))
        })
    }

    /// The points where the curves meet, in order: each curve's start, and the last curve's
    /// end when the wire is open.
    fn vertices(&self, py: Python<'_>) -> PyResult<Vec<Point>> {
        detach(py, || {
            let mut out = Vec::with_capacity(self.curves.len() + 1);
            for c in &self.curves {
                out.push(tup(ends_of(c, "vertices")?[0]));
            }
            if !self.closed {
                if let Some(c) = self.curves.last() {
                    out.push(tup(ends_of(c, "vertices")?[1]));
                }
            }
            Ok(out)
        })
    }

    /// The same chain run the other way.
    fn reversed(&self, py: Python<'_>) -> PyResult<Wire> {
        detach(py, || {
            let curves = self
                .curves
                .iter()
                .rev()
                .map(|c| reversed_record(c, "reversed"))
                .collect::<KResult<Vec<_>>>()?;
            Ok(Wire {
                curves,
                closed: self.closed,
                tolerance: self.tolerance,
            })
        })
    }

    /// The exact arc length of each curve over its interval.
    fn lengths(&self, py: Python<'_>) -> PyResult<Vec<f64>> {
        detach(py, || lengths(&self.curves))
    }

    /// The wire's exact arc length.
    fn length(&self, py: Python<'_>) -> PyResult<f64> {
        detach(py, || Ok(lengths(&self.curves)?.iter().sum()))
    }

    /// The point `distance` along the wire from its start:
    /// `(point, unit tangent or None, curve index, parameter on that curve)`.
    fn point_at_length(
        &self,
        py: Python<'_>,
        distance: f64,
    ) -> PyResult<(Point, Option<Point>, usize, f64)> {
        detach(py, || at_length(&self.curves, distance))
    }

    /// The point at `fraction` of the wire's length (0 its start, 1 its end).
    fn position_at(&self, py: Python<'_>, fraction: f64) -> PyResult<Point> {
        detach(py, || {
            let total: f64 = lengths(&self.curves)?.iter().sum();
            Ok(at_length(&self.curves, fraction * total)?.0)
        })
    }

    /// The unit tangent at `fraction` of the wire's length.
    fn tangent_at(&self, py: Python<'_>, fraction: f64) -> PyResult<Point> {
        detach(py, || {
            let total: f64 = lengths(&self.curves)?.iter().sum();
            at_length(&self.curves, fraction * total)?
                .1
                .ok_or_else(|| argument("tangent_at"))
        })
    }

    /// The point of the wire nearest `point`: `(nearest, curve index, parameter, distance)`.
    fn closest_point(&self, py: Python<'_>, point: [f64; 3]) -> PyResult<(Point, usize, f64, f64)> {
        detach(py, || {
            let mut best: Option<(Point, usize, f64, f64)> = None;
            for (i, (c, iv)) in self.curves.iter().enumerate() {
                if let Some(p) =
                    ops_curve::closest_point_over(c, *iv, point, 1e-9).kernel("closest_point")?
                {
                    if best.is_none_or(|b| p.distance < b.3) {
                        best = Some((tup(p.point), i, p.parameter, p.distance));
                    }
                }
            }
            best.ok_or_else(|| argument("closest_point"))
        })
    }

    /// The axis-aligned bounding box of the wire, `(min, max)`: the kernel's tight box of
    /// each curve, taken together.
    fn bounding_box(&self, py: Python<'_>) -> PyResult<(Point, Point)> {
        detach(py, || {
            let mut lo = [f64::INFINITY; 3];
            let mut hi = [f64::NEG_INFINITY; 3];
            for c in &self.curves {
                let (a, b) = curve_box(c)?;
                for (i, (x, y)) in [(a.0, b.0), (a.1, b.1), (a.2, b.2)].into_iter().enumerate() {
                    lo[i] = lo[i].min(x);
                    hi[i] = hi[i].max(y);
                }
            }
            Ok((tup(lo), tup(hi)))
        })
    }

    /// The plane the wire lies in, `(origin, unit normal)`, certified by the kernel; `None`
    /// for a wire in no one plane or on one line.
    fn plane(&self, py: Python<'_>) -> PyResult<Option<(Point, Point)>> {
        detach(py, || {
            let records = self
                .curves
                .iter()
                .map(|h| bounded(h, "plane"))
                .collect::<KResult<Vec<_>>>()?;
            Ok(solidcore_ops::curve_plane::plane_of(&records)
                .kernel("plane")?
                .map(|p| (tup(p.origin), tup(p.normal))))
        })
    }

    /// Where the wire crosses `curve`: `(curve index, t on that curve, t on curve, point)`.
    #[pyo3(signature = (curve, tolerance = 1e-7))]
    fn intersections(
        &self,
        py: Python<'_>,
        curve: PyRef<'_, Curve>,
        tolerance: f64,
    ) -> PyResult<Vec<(usize, f64, f64, Point)>> {
        let other = (curve.record().clone(), curve.bounds());
        detach(py, || {
            let mut out = Vec::new();
            for (i, c) in self.curves.iter().enumerate() {
                for (ta, tb, p) in crossings_of(c, &other, None, tolerance)? {
                    out.push((i, ta, tb, p));
                }
            }
            Ok(out)
        })
    }

    /// The wire as one spline: its curves' exact NURBS forms joined end to end
    /// ([`solidcore_ops::curve::join_curves`]).
    fn to_curve(&self, py: Python<'_>) -> PyResult<Curve> {
        detach(py, || {
            let mut joined: Option<Record> = None;
            for c in &self.curves {
                let n = nurbs_over(c, "to_curve")?;
                joined = Some(match joined {
                    None => n,
                    Some(j) => ops_curve::join_curves(&j, &n, self.tolerance.max(1e-9))
                        .kernel("to_curve")?,
                });
            }
            let j = joined.ok_or_else(|| argument("to_curve"))?;
            crate::curve_ext::whole(j, "to_curve")
        })
    }

    /// The wire offset `distance` in its plane (square to `normal`, or the kernel's plane of
    /// the wire) to `side` (`"left"`, `"right"` or `"both"`, seen down the normal; on a closed
    /// wire also `"outside"` or `"inside"`, the side whose offset bounds the larger or smaller
    /// area of planar faces, [`solidcore_ops::sweep::planar_faces`]), its corners
    /// `"arc"` (round), `"intersection"` (the offsets extended to meet) or `"chamfer"`: the
    /// kernel's simultaneous offset of the chain, the loops where it crosses itself trimmed off,
    /// its pieces splines within `tolerance`, chained into wires.
    #[pyo3(signature = (distance, side = "left", corner = "arc", normal = None, tolerance = 1e-6))]
    fn offset_2d(
        &self,
        py: Python<'_>,
        distance: f64,
        side: &str,
        corner: &str,
        normal: Option<[f64; 3]>,
        tolerance: f64,
    ) -> PyResult<Vec<Wire>> {
        const OP: &str = "offset_2d";
        let side_name = side;
        let side = match side {
            "left" => Some(OffsetDirection::LeftHandSide),
            "right" => Some(OffsetDirection::RightHandSide),
            "both" => Some(OffsetDirection::BothSides),
            "outside" | "inside" if self.closed => None,
            _ => return Err(argument(OP).into_py(py)),
        };
        let outside = side_name == "outside";
        let corner = match corner {
            "arc" => OffsetCornerType::FilletCorner,
            "intersection" => OffsetCornerType::LinearExtension,
            "chamfer" => OffsetCornerType::LinearChamfer,
            _ => return Err(argument(OP).into_py(py)),
        };
        let joint = (4.0 * tolerance).max(self.tolerance);
        detach(py, || {
            let n = normal_of(&self.curves, normal, OP)?;
            let offset = |side| -> KResult<Vec<Wire>> {
                let pieces = offset_pieces(
                    &self.curves,
                    self.closed,
                    n,
                    distance,
                    side,
                    corner,
                    tolerance,
                    OP,
                )?;
                chains(pieces, joint)?
                    .into_iter()
                    .map(|c| wire_of(c, joint, OP))
                    .collect()
            };
            if let Some(side) = side {
                return offset(side);
            }
            // a closed wire's outside is the side whose offset bounds the larger area
            let left = offset(OffsetDirection::LeftHandSide)?;
            let right = offset(OffsetDirection::RightHandSide)?;
            let left_area = enclosed_area(&left)?;
            let right_area = enclosed_area(&right)?;
            Ok(if (left_area > right_area) == outside {
                left
            } else {
                right
            })
        })
    }

    /// The wire with the corners at `vertices` rounded to `radius` (vertex `i` is where curve
    /// `i - 1` meets curve `i`; on a closed wire vertex 0 is where the last meets the first),
    /// in the plane square to `normal` (or the kernel's plane of the wire): each pair of curves
    /// trimmed where the kernel's tangent arc meets them, the arc between.
    #[pyo3(signature = (radius, vertices, normal = None, tolerance = 1e-7))]
    fn fillet_2d(
        &self,
        py: Python<'_>,
        radius: f64,
        vertices: Vec<usize>,
        normal: Option<[f64; 3]>,
        tolerance: f64,
    ) -> PyResult<Wire> {
        detach(py, || {
            let n = normal_of(&self.curves, normal, "fillet_2d")?;
            corners(self, vertices, |a, b| {
                fillet_corner(a, b, radius, n, tolerance)
            })
        })
    }

    /// The wire with the corners at `vertices` cut by a line from `distance` along the curve
    /// before the corner to `distance2` (default `distance`) along the curve after it, both
    /// measured as arc length from the corner (vertices numbered as in [`Wire::fillet_2d`]).
    #[pyo3(signature = (distance, vertices, distance2 = None))]
    fn chamfer_2d(
        &self,
        py: Python<'_>,
        distance: f64,
        vertices: Vec<usize>,
        distance2: Option<f64>,
    ) -> PyResult<Wire> {
        let d2 = distance2.unwrap_or(distance);
        detach(py, || {
            corners(self, vertices, |a, b| chamfer_corner(a, b, distance, d2))
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "<Wire of {} curve{}{}>",
            self.curves.len(),
            if self.curves.len() == 1 { "" } else { "s" },
            if self.closed { ", closed" } else { "" }
        )
    }
}

/// The area of the planar faces the closed wires `wires` bound, the kernel's.
fn enclosed_area(wires: &[Wire]) -> KResult<f64> {
    const OP: &str = "offset_2d";
    let mut curves = Vec::new();
    for w in wires {
        if !w.closed {
            return Err(refused(
                OP,
                "an offset of a closed wire that does not close",
            ));
        }
        for h in &w.curves {
            curves.push(sweep_curve(h, OP)?);
        }
    }
    let sheet = solidcore_ops::sweep::planar_faces(&curves).kernel(OP)?;
    sheet.area(crate::body::ACCURACY).kernel(OP)
}

/// The arc lengths of `curves`, the kernel's.
fn lengths(curves: &[Held]) -> KResult<Vec<f64>> {
    curves
        .iter()
        .map(|(c, iv)| ops_curve::arc_length(c, Some(*iv)).kernel("length"))
        .collect()
}

/// The point `distance` along the chain, its tangent, curve index and parameter.
fn at_length(curves: &[Held], distance: f64) -> KResult<(Point, Option<Point>, usize, f64)> {
    const OP: &str = "point_at_length";
    if !distance.is_finite() {
        return Err(argument(OP));
    }
    let ls = lengths(curves)?;
    let mut left = distance.max(0.0);
    let last = curves.len().checked_sub(1).ok_or_else(|| argument(OP))?;
    for (i, (c, iv)) in curves.iter().enumerate() {
        let l = ls.get(i).copied().unwrap_or(0.0);
        if left <= l || i == last {
            let s = ops_curve::point_at_arc_length(c, Some(*iv), false, left.min(l)).kernel(OP)?;
            return Ok((tup(s.point), s.tangent.map(tup), i, s.parameter));
        }
        left -= l;
    }
    Err(argument(OP))
}

/// What a corner becomes: the curve before it ending earlier, the curve after it starting
/// later, and the curve put between them.
struct Corner {
    before: Held,
    after: Held,
    between: Held,
}

/// `wire` with each of `vertices` replaced by what `at` makes of its two curves.
fn corners(
    wire: &Wire,
    mut vertices: Vec<usize>,
    at: impl Fn(&Held, &Held) -> KResult<Corner>,
) -> KResult<Wire> {
    const OP: &str = "corner";
    let n = wire.curves.len();
    vertices.sort_unstable();
    vertices.dedup();
    // a slot per curve for what goes after it
    let mut curves: Vec<Held> = wire.curves.clone();
    let mut after: Vec<Option<Held>> = vec![None; n];
    for v in vertices {
        let (i_before, i_after) = match v {
            0 if wire.closed && n >= 2 => (n - 1, 0),
            v if v >= 1 && v < n => (v - 1, v),
            _ => return Err(argument(OP)),
        };
        let (Some(a), Some(b)) = (curves.get(i_before), curves.get(i_after)) else {
            return Err(argument(OP));
        };
        let made = at(a, b)?;
        curves[i_before] = made.before;
        curves[i_after] = made.after;
        after[i_before] = Some(made.between);
    }
    let mut out = Vec::with_capacity(n * 2);
    for (c, extra) in curves.into_iter().zip(after) {
        out.push(c);
        if let Some(e) = extra {
            out.push(e);
        }
    }
    Wire::make(out, wire.tolerance, OP)
}

/// The round of radius `r` at the corner where `a` ends and `b` starts, in the plane square to
/// `n`.
fn fillet_corner(a: &Held, b: &Held, r: f64, n: [f64; 3], tolerance: f64) -> KResult<Corner> {
    const OP: &str = "fillet_2d";
    if !(r.is_finite() && r > 0.0) {
        return Err(argument(OP));
    }
    let corner = ends_of(a, OP)?[1];
    let tol = tolerance.max(1e-9);
    // the centre: where the two curves' offsets by r cross, on the side they do, nearest the
    // corner
    let mut best: Option<([f64; 3], bool, f64)> = None;
    for left in [true, false] {
        let side = if left {
            OffsetDirection::LeftHandSide
        } else {
            OffsetDirection::RightHandSide
        };
        let oa = offset_pieces(
            std::slice::from_ref(a),
            false,
            n,
            r,
            side,
            OffsetCornerType::FilletCorner,
            tol,
            OP,
        );
        let ob = offset_pieces(
            std::slice::from_ref(b),
            false,
            n,
            r,
            side,
            OffsetCornerType::FilletCorner,
            tol,
            OP,
        );
        let (Ok(oa), Ok(ob)) = (oa, ob) else {
            continue;
        };
        for pa in &oa {
            for pb in &ob {
                for (_, _, p) in crossings_of(pa, pb, None, tol)? {
                    let p = [p.0, p.1, p.2];
                    let d = distance(p, corner);
                    if best.is_none_or(|b| d < b.2) {
                        best = Some((p, left, d));
                    }
                }
            }
        }
    }
    let Some((centre, left, _)) = best else {
        return Err(refused(
            OP,
            "no round of that radius fits the corner (the curves are too short, or meet tangent)",
        ));
    };
    let foot = |h: &Held| {
        ops_curve::closest_point_over(&h.0, h.1, centre, 1e-9)
            .kernel(OP)?
            .ok_or_else(|| argument(OP))
    };
    let (fa, fb) = (foot(a)?, foot(b)?);
    if distance(fa.point, fb.point) <= tol {
        return Err(refused(
            OP,
            "the curves meet tangent at the corner: there is nothing to round",
        ));
    }
    // a corner turning left is rounded anticlockwise about the normal, one turning right
    // clockwise
    let axis = if left { n } else { [-n[0], -n[1], -n[2]] };
    let arc = ops_curve::arc_about(centre, axis, fa.point, fb.point).kernel(OP)?;
    let arc = crate::curve_ext::whole(arc, OP)?;
    if !(fa.parameter > a.1[0] && fb.parameter < b.1[1]) {
        return Err(refused(
            OP,
            "the round of that radius takes a whole curve at the corner",
        ));
    }
    Ok(Corner {
        before: (a.0.clone(), [a.1[0], fa.parameter]),
        after: (b.0.clone(), [fb.parameter, b.1[1]]),
        between: (arc.record().clone(), arc.bounds()),
    })
}

/// The chamfer at the corner where `a` ends and `b` starts: from `d1` back along `a` to `d2`
/// on along `b`, both arc lengths from the corner.
fn chamfer_corner(a: &Held, b: &Held, d1: f64, d2: f64) -> KResult<Corner> {
    const OP: &str = "chamfer_2d";
    if !(d1.is_finite() && d1 > 0.0 && d2.is_finite() && d2 > 0.0) {
        return Err(argument(OP));
    }
    let sa = ops_curve::point_at_arc_length(&a.0, Some(a.1), true, d1).kernel(OP)?;
    let sb = ops_curve::point_at_arc_length(&b.0, Some(b.1), false, d2).kernel(OP)?;
    if sa.past_end || sb.past_end || !(sa.parameter > a.1[0] && sb.parameter < b.1[1]) {
        return Err(refused(OP, "the chamfer takes a whole curve at the corner"));
    }
    let line = checked(
        Record::Line {
            start: sa.point,
            end: sb.point,
        },
        [0.0, 1.0],
        OP,
    )?;
    Ok(Corner {
        before: (a.0.clone(), [a.1[0], sa.parameter]),
        after: (b.0.clone(), [sb.parameter, b.1[1]]),
        between: (line.record().clone(), line.bounds()),
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Wire>()
}
