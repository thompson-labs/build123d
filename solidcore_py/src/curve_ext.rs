//! More of a free [`Curve`]: constructors (arcs, ellipses, conics, B-splines, Beziers,
//! interpolated and approximated splines, helices, polylines), edits (trim, reverse, split,
//! extend, join, exact NURBS form, planar offset) and queries (crossings with another curve or a
//! plane, bounding box, plane, closedness, projection onto a face).
//!
//! A curve value is a record curve over an interval of its parameter, so trimming, splitting
//! and reversing a curve are new intervals (and, for a reversal, the same record read the other
//! way). The kernel is asked for a curve that ends where its interval ends only when an
//! operation takes whole curves ([`bounded`], [`nurbs_over`]): a spline is cut there by the
//! kernel's knot insertion ([`solidcore_ops::curve_knots::split_at`]); a conic or polyline is
//! made as the kernel's curve over the interval, trimmed by the kernel and read back as its exact
//! NURBS form ([`solidcore::curve::from_parameters`]). Every point, length, crossing and offset
//! is the kernel's.

use std::f64::consts::TAU;

use pyo3::prelude::*;
use solidcore::curve::curve::Curve as KCurve;
use solidcore::curve::from_parameters::{from_parameters, record_of};
use solidcore::geom::extent1d::Extent1d;
use solidcore::nurbs::b_spline_curve_n_lib::TrimMode;
use solidcore::{Point3, Vec3};
use solidcore_ops::curve as ops_curve;
use solidcore_ops::curve_fit;
use solidcore_ops::curve_knots;
use solidcore_ops::eval_curve::ExactCurve;
use solidcore_ops::session::run;
use solidcore_ops::sweep::Curve as SweepCurve;
use solidcore_record::brep::{
    check_curve, check_interval, Budget, Curve as Record, Frame, Natural,
};

use crate::body::Body;
use crate::curve::Curve;
use crate::errors::{argument, detach, failure, gap, KResult, Kernel};
use crate::place;

type Point = (f64, f64, f64);

/// A record curve and its interval.
pub(crate) type Held = (Record, [f64; 2]);

/// A point along a curve: the point, its unit tangent where there is one, its parameter.
type Sample = (Point, Option<Point>, f64);

/// Where a curve meets a plane: whether it lies in it, the isolated crossings in the plane's
/// own coordinates, the parameter intervals lying in it.
type PlaneMeeting = (bool, Vec<(f64, f64)>, Vec<(f64, f64)>);

fn tup(p: [f64; 3]) -> Point {
    (p[0], p[1], p[2])
}

/// Two parameters that are one to the rounding of their size.
pub(crate) fn same(a: f64, b: f64) -> bool {
    (a - b).abs() <= 1e-12 * (1.0 + a.abs().max(b.abs()))
}

/// The two end points of `curve` over `interval`.
pub(crate) fn ends_of(held: &Held, operation: &str) -> KResult<[[f64; 3]; 2]> {
    let exact = ExactCurve::new(&held.0).map_err(|e| failure(operation, e))?;
    let at = |t: f64| {
        exact
            .point(t)
            .map(|p| [p.x, p.y, p.z])
            .ok_or_else(|| argument(operation))
    };
    Ok([at(held.1[0])?, at(held.1[1])?])
}

/// The distance between two points, the kernel's.
pub(crate) fn distance(a: [f64; 3], b: [f64; 3]) -> f64 {
    Point3::new(a[0], a[1], a[2]).distance(Point3::new(b[0], b[1], b[2]))
}

/// `curve` checked as a record curve and as a curve the kernel evaluates.
pub(crate) fn checked(curve: Record, interval: [f64; 2], operation: &str) -> KResult<Curve> {
    check_curve(&curve, &mut Budget::input()).map_err(|_| argument(operation))?;
    ExactCurve::new(&curve).map_err(|e| failure(operation, e))?;
    if !matches!(curve, Record::Line { .. }) {
        check_interval(&interval, curve.natural()).map_err(|_| argument(operation))?;
    } else if !(interval[0].is_finite() && interval[1].is_finite() && interval[0] < interval[1]) {
        return Err(argument(operation));
    }
    Ok(Curve::new(curve, interval))
}

/// The domain of a spline's knots, `[knots[degree], knots[count]]`.
fn spline_domain(knots: &[f64], count: usize) -> Option<[f64; 2]> {
    let degree = knots.len().checked_sub(count + 1)?;
    Some([*knots.get(degree)?, *knots.get(count)?])
}

/// The record reversed: the same points, its parameter running the other way. A line's ends
/// swap, a circle's or ellipse's frame takes its y axis the other way (`t` becomes `-t`), a
/// polyline's or spline's points and knots are taken in reverse (`t` becomes `a + b - t` for
/// its domain `[a, b]`). The interval follows.
pub(crate) fn reversed_record(held: &Held, operation: &str) -> KResult<Held> {
    let (curve, [t0, t1]) = held;
    let neg = |v: [f64; 3]| [-v[0], -v[1], -v[2]];
    Ok(match curve {
        Record::Line { start, end } => (
            Record::Line {
                start: *end,
                end: *start,
            },
            [1.0 - t1, 1.0 - t0],
        ),
        Record::Circle { frame, radius } => (
            Record::Circle {
                frame: Frame {
                    origin: frame.origin,
                    x_axis: frame.x_axis,
                    y_axis: neg(frame.y_axis),
                },
                radius: *radius,
            },
            [-t1, -t0],
        ),
        Record::Ellipse { frame, radii } => (
            Record::Ellipse {
                frame: Frame {
                    origin: frame.origin,
                    x_axis: frame.x_axis,
                    y_axis: neg(frame.y_axis),
                },
                radii: *radii,
            },
            [-t1, -t0],
        ),
        Record::Polyline { points } => {
            let last = points.len().saturating_sub(1) as f64;
            let mut p = points.clone();
            p.reverse();
            (Record::Polyline { points: p }, [last - t1, last - t0])
        }
        Record::Spline { knots, points } => {
            let (a, b) = (
                knots.first().copied().unwrap_or(0.0),
                knots.last().copied().unwrap_or(0.0),
            );
            let k: Vec<f64> = knots.iter().rev().map(|u| a + b - u).collect();
            let mut p = points.clone();
            p.reverse();
            (
                Record::Spline {
                    knots: k,
                    points: p,
                },
                [a + b - t1, a + b - t0],
            )
        }
        Record::RationalSpline { knots, homogeneous } => {
            let (a, b) = (
                knots.first().copied().unwrap_or(0.0),
                knots.last().copied().unwrap_or(0.0),
            );
            let k: Vec<f64> = knots.iter().rev().map(|u| a + b - u).collect();
            let mut h = homogeneous.clone();
            h.reverse();
            (
                Record::RationalSpline {
                    knots: k,
                    homogeneous: h,
                },
                [a + b - t1, a + b - t0],
            )
        }
        Record::SurfaceIntersection { .. } => {
            return Err(gap(operation, "reversing a traced intersection curve"))
        }
    })
}

/// A spline or rational spline cut to `interval` by the kernel's knot insertion, its
/// parameter unchanged ([`curve_knots::split_at`]). An end within the kernel's snap of the
/// domain's end is the domain's end.
fn split_spline(
    curve: &Record,
    domain: [f64; 2],
    interval: [f64; 2],
    operation: &str,
) -> KResult<Record> {
    let snap = 1e-6 * (domain[1] - domain[0]).abs();
    let mut c = curve.clone();
    if interval[0] - domain[0] > snap {
        c = curve_knots::split_at(&c, interval[0]).kernel(operation)?.1;
    }
    if domain[1] - interval[1] > snap {
        c = curve_knots::split_at(&c, interval[1]).kernel(operation)?.0;
    }
    Ok(c)
}

/// The kernel's curve of `held`, trimmed to its interval, and that interval in the kernel's
/// parameter (degrees on a conic). For use inside a kernel session.
pub(crate) fn kernel_curve(
    k: &solidcore::kernel::Kernel,
    held: &solidcore::eval::Curve,
    interval: [f64; 2],
) -> solidcore::Result<(KCurve, Extent1d)> {
    let made = from_parameters(k, held, interval)?;
    let mut c = made.curve;
    let mut ivl = made.interval;
    c.trim(k, &mut ivl, TrimMode::Silent)?;
    Ok((c, ivl))
}

/// The kernel's NURBS form of `curve` over `interval` (a conic's or polyline's), as the record
/// holds it, and the interval of it the curve runs over.
fn kernel_nurbs(
    curve: &Record,
    interval: [f64; 2],
    operation: &'static str,
) -> KResult<(Record, [f64; 2])> {
    let ec = solidcore_convert::curve(curve).map_err(|_| argument(operation))?;
    let made = run(operation, |k| {
        let (c, ivl) = kernel_curve(k, &ec, interval)?;
        let back = record_of(k, &c, &ivl)?;
        Ok(Some((back.nurbs.unwrap_or(back.curve), back.interval)))
    })
    .kernel(operation)?
    .ok_or_else(|| argument(operation))?;
    let rec = solidcore_convert::record_curve(made.0).map_err(|_| argument(operation))?;
    Ok((rec, made.1))
}

/// `held` as a spline or rational spline whose domain is exactly its interval: a line as its
/// degree-1 spline between its ends ([`ops_curve::cv_curve`]), a spline cut by
/// [`split_spline`], a conic or polyline the kernel's NURBS form over the interval.
pub(crate) fn nurbs_over(held: &Held, operation: &'static str) -> KResult<Record> {
    let (curve, interval) = held;
    match curve {
        Record::Line { .. } => {
            let [a, b] = ends_of(held, operation)?;
            ops_curve::cv_curve(&[a, b], 1).kernel(operation)
        }
        Record::Spline { knots, points } => {
            let domain = spline_domain(knots, points.len()).ok_or_else(|| argument(operation))?;
            match split_spline(curve, domain, *interval, operation) {
                Ok(c) => Ok(c),
                // a closed periodic spline: the kernel clamps it on the way
                Err(_) => nurbs_from_kernel(curve, *interval, operation),
            }
        }
        Record::RationalSpline { knots, homogeneous } => {
            let domain =
                spline_domain(knots, homogeneous.len()).ok_or_else(|| argument(operation))?;
            match split_spline(curve, domain, *interval, operation) {
                Ok(c) => Ok(c),
                Err(_) => nurbs_from_kernel(curve, *interval, operation),
            }
        }
        Record::SurfaceIntersection { .. } => Err(gap(
            operation,
            "a traced intersection curve as a spline over an interval",
        )),
        _ => nurbs_from_kernel(curve, *interval, operation),
    }
}

/// [`kernel_nurbs`] cut to the interval it runs over where the kernel's form runs past it.
fn nurbs_from_kernel(
    curve: &Record,
    interval: [f64; 2],
    operation: &'static str,
) -> KResult<Record> {
    let (rec, ivl) = kernel_nurbs(curve, interval, operation)?;
    let domain = match &rec {
        Record::Spline { knots, points } => spline_domain(knots, points.len()),
        Record::RationalSpline { knots, homogeneous } => spline_domain(knots, homogeneous.len()),
        _ => None,
    }
    .ok_or_else(|| argument(operation))?;
    if same(domain[0], ivl[0]) && same(domain[1], ivl[1]) {
        Ok(rec)
    } else {
        split_spline(&rec, domain, ivl, operation)
    }
}

/// `held` as a record curve whose own range is its interval, for operations that take whole
/// curves: a line as the segment between the points of its interval's ends, a whole circle or
/// ellipse (its interval `[0, 2 pi]`) and a whole polyline or spline as they are, anything else
/// its exact NURBS form over the interval ([`nurbs_over`]).
pub(crate) fn bounded(held: &Held, operation: &'static str) -> KResult<Record> {
    let (curve, [t0, t1]) = held;
    match curve {
        Record::Line { .. } => {
            let [a, b] = ends_of(held, operation)?;
            Ok(Record::Line { start: a, end: b })
        }
        Record::Circle { .. } | Record::Ellipse { .. } if same(*t0, 0.0) && same(*t1, TAU) => {
            Ok(curve.clone())
        }
        Record::Polyline { points } if same(*t0, 0.0) && same(*t1, (points.len() - 1) as f64) => {
            Ok(curve.clone())
        }
        Record::Spline { knots, points }
            if spline_domain(knots, points.len())
                .is_some_and(|d| same(d[0], *t0) && same(d[1], *t1)) =>
        {
            Ok(curve.clone())
        }
        Record::RationalSpline { knots, homogeneous }
            if spline_domain(knots, homogeneous.len())
                .is_some_and(|d| same(d[0], *t0) && same(d[1], *t1)) =>
        {
            Ok(curve.clone())
        }
        _ => nurbs_over(held, operation),
    }
}

/// The own range of a bounded record (as [`bounded`] gives it).
pub(crate) fn own_range(curve: &Record) -> Option<[f64; 2]> {
    match (curve, curve.natural()) {
        (Record::Line { .. }, _) => Some([0.0, 1.0]),
        (_, Natural::Periodic) => Some([0.0, TAU]),
        (_, Natural::Range(lo, hi)) => (lo.is_finite() && hi.is_finite()).then_some([lo, hi]),
    }
}

/// `held` as a curve of a profile, path or section ([`SweepCurve`]): a line between the points
/// of its interval's ends, a circle as the arc over its interval, a spline over all of its
/// knots, and any other curve (an ellipse, polyline, spline over part of its knots) as its
/// exact NURBS form over the interval ([`nurbs_over`]).
pub(crate) fn sweep_curve(held: &Held, operation: &'static str) -> KResult<SweepCurve> {
    let (curve, interval) = held;
    match curve {
        Record::Line { .. } => {
            let [a, b] = ends_of(held, operation)?;
            return Ok(SweepCurve::Line { start: a, end: b });
        }
        Record::Circle { frame, radius } => {
            let circle = solidcore_ops::datum::curve_circle(curve).kernel(operation)?;
            return Ok(SweepCurve::Arc {
                center: circle.centre,
                axis: circle.axis,
                reference: frame.x_axis,
                radius: *radius,
                start: interval[0],
                end: interval[1],
            });
        }
        _ => {}
    }
    let whole = match bounded(held, operation)? {
        Record::Line { start, end } => return Ok(SweepCurve::Line { start, end }),
        c @ (Record::Spline { .. } | Record::RationalSpline { .. }) => c,
        _ => nurbs_over(held, operation)?,
    };
    nurbs_profile(&whole, operation)
}

/// A spline or rational spline over all of its knots as a [`SweepCurve::Nurbs`].
fn nurbs_profile(curve: &Record, operation: &str) -> KResult<SweepCurve> {
    let degree = |knots: usize, points: usize| {
        knots
            .checked_sub(points)
            .and_then(|d| d.checked_sub(1))
            .filter(|d| *d >= 1)
            .ok_or_else(|| argument(operation))
    };
    match curve {
        Record::Spline { knots, points } => Ok(SweepCurve::Nurbs {
            degree: degree(knots.len(), points.len())?,
            points: points.iter().map(|p| [p[0], p[1], p[2], 1.0]).collect(),
            knots: knots.clone(),
        }),
        Record::RationalSpline { knots, homogeneous } => {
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
                degree: degree(knots.len(), homogeneous.len())?,
                points,
                knots: knots.clone(),
            })
        }
        _ => Err(argument(operation)),
    }
}

/// A sweep curve back as a record curve and interval.
pub(crate) fn from_sweep(c: &SweepCurve, operation: &str) -> KResult<Curve> {
    match c {
        SweepCurve::Line { start, end } => checked(
            Record::Line {
                start: *start,
                end: *end,
            },
            [0.0, 1.0],
            operation,
        ),
        // the kernel's projections and drops give NURBS; an arc would need its frame
        SweepCurve::Arc { .. } => Err(gap(
            operation,
            "reading an arc of a profile back as a curve",
        )),
        SweepCurve::Nurbs {
            degree: _,
            points,
            knots,
        } => {
            let rational = points.iter().any(|p| p[3] != 1.0);
            let rec = if rational {
                Record::RationalSpline {
                    knots: knots.clone(),
                    homogeneous: points
                        .iter()
                        .map(|p| [p[0] * p[3], p[1] * p[3], p[2] * p[3], p[3]])
                        .collect(),
                }
            } else {
                Record::Spline {
                    knots: knots.clone(),
                    points: points.iter().map(|p| [p[0], p[1], p[2]]).collect(),
                }
            };
            let domain = own_range(&rec).ok_or_else(|| argument(operation))?;
            checked(rec, domain, operation)
        }
    }
}

/// A record curve the kernel made, over its own range.
pub(crate) fn whole(curve: Record, operation: &str) -> KResult<Curve> {
    let range = own_range(&curve).ok_or_else(|| argument(operation))?;
    checked(curve, range, operation)
}

/// The kernel's record of its curve `c` over its natural interval, converted.
fn record_from_kernel(
    k: &solidcore::kernel::Kernel,
    c: &KCurve,
) -> solidcore::Result<Option<(solidcore::eval::Curve, [f64; 2])>> {
    let back = record_of(k, c, &c.natural_interval())?;
    Ok(Some((back.nurbs.unwrap_or(back.curve), back.interval)))
}

fn side_of(side: &str, operation: &str) -> KResult<ops_curve::OffsetSide> {
    match side {
        "left" => Ok(ops_curve::OffsetSide::Left),
        "right" => Ok(ops_curve::OffsetSide::Right),
        _ => Err(argument(operation)),
    }
}

/// Whether a parameter of a crossing lies on `interval` of a curve whose parameter is periodic
/// (a circle's or ellipse's, radians) or not, within `slack` of the parameter.
fn on_interval(t: f64, interval: [f64; 2], periodic: bool) -> bool {
    let slack = 1e-9 * (1.0 + (interval[1] - interval[0]).abs());
    if !periodic {
        return t >= interval[0] - slack && t <= interval[1] + slack;
    }
    let turns = ((interval[0] - t) / TAU).ceil();
    let t = t + turns * TAU;
    t >= interval[0] - slack && t <= interval[1] + slack
        || (t - TAU) >= interval[0] - slack && (t - TAU) <= interval[1] + slack
}

#[pymethods]
impl Curve {
    // ---- constructors ---------------------------------------------------------------------

    /// The arc about `center`, anticlockwise about `normal`, from `start` to the direction of
    /// `end` (its radius `start`'s distance from the axis): the kernel's exact rational
    /// quadratic on `[0, 1]` ([`ops_curve::arc_about`]).
    #[staticmethod]
    fn arc_about(
        py: Python<'_>,
        center: [f64; 3],
        normal: [f64; 3],
        start: [f64; 3],
        end: [f64; 3],
    ) -> PyResult<Curve> {
        detach(py, || {
            let c = ops_curve::arc_about(center, normal, start, end).kernel("arc_about")?;
            whole(c, "arc_about")
        })
    }

    /// The whole circle through three points, starting at the first and running through the
    /// second ([`ops_curve::circle_through`]).
    #[staticmethod]
    fn circle_through(py: Python<'_>, a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> PyResult<Curve> {
        detach(py, || {
            let r = ops_curve::circle_through([a, b, c]).kernel("circle_through")?;
            whole(r, "circle_through")
        })
    }

    /// The arc from `a` through `b` to `c` ([`ops_curve::arc_through`]).
    #[staticmethod]
    fn arc_through(py: Python<'_>, a: [f64; 3], b: [f64; 3], c: [f64; 3]) -> PyResult<Curve> {
        detach(py, || {
            let r = ops_curve::arc_through([a, b, c]).kernel("arc_through")?;
            whole(r, "arc_through")
        })
    }

    /// The arc from `start`, leaving along `tangent`, to `end`: its plane the kernel's frame
    /// through `start` with `tangent` and the chord to `end` (`Axis2Placement`), its centre the
    /// kernel's tangent-arc centre in that frame ([`solidcore_ops::sketch_arc::tangent_arc_centre`]),
    /// the arc [`ops_curve::arc_about`] it. Refused where `end` lies on the tangent line.
    #[staticmethod]
    fn tangent_arc(
        py: Python<'_>,
        start: [f64; 3],
        tangent: [f64; 3],
        end: [f64; 3],
    ) -> PyResult<Curve> {
        use solidcore::geom::axis2_placement::Axis2Placement;
        const OP: &str = "tangent_arc";
        detach(py, || {
            let (p, q) = (v3k(start), v3k(end));
            let mut frame = Axis2Placement::IDENTITY;
            frame
                .set_canonical(p, vk(tangent), q - p)
                .map_err(|_| argument(OP))?;
            let local = frame.invert().transform_point(q);
            let Some((c, _)) = solidcore_ops::sketch_arc::tangent_arc_centre(
                [0.0, 0.0],
                [local.x, local.y],
                [1.0, 0.0],
            ) else {
                return Err(failure(
                    OP,
                    solidcore_ops::Error::Refused {
                        operation: OP,
                        reason: "the end lies on the tangent line: no arc leaves along it",
                    },
                ));
            };
            let centre = frame.transform_point(Point3::new(c[0], c[1], 0.0));
            let z = frame.z_axis();
            let arc =
                ops_curve::arc_about([centre.x, centre.y, centre.z], [z.x, z.y, z.z], start, end)
                    .kernel(OP)?;
            whole(arc, OP)
        })
    }

    /// The whole ellipse about `center` with semi-axis `major_radius` along the unit `x_dir`
    /// and `minor_radius` along the unit `y_dir` (square to `x_dir`), its parameter the angle
    /// from `x_dir` towards `y_dir`, on `[0, 2 pi]`; the record's ellipse, its exact NURBS
    /// form proved on it by the kernel.
    #[staticmethod]
    fn ellipse(
        py: Python<'_>,
        center: [f64; 3],
        x_dir: [f64; 3],
        y_dir: [f64; 3],
        major_radius: f64,
        minor_radius: f64,
    ) -> PyResult<Curve> {
        detach(py, || {
            let rec = Record::Ellipse {
                frame: Frame {
                    origin: center,
                    x_axis: x_dir,
                    y_axis: y_dir,
                },
                radii: [major_radius, minor_radius],
            };
            if !(major_radius > 0.0 && minor_radius > 0.0) {
                return Err(argument("ellipse"));
            }
            let c = checked(rec.clone(), [0.0, TAU], "ellipse")?;
            // the kernel proves its NURBS form on the record's ellipse
            kernel_nurbs(&rec, [0.0, TAU], "ellipse")?;
            Ok(c)
        })
    }

    /// The B-spline with control points `poles`, the flat knot vector `knots` (as many knots
    /// as poles plus degree plus one) and, when given, a positive weight for each pole (a
    /// rational spline), over its knots' domain.
    #[staticmethod]
    #[pyo3(signature = (poles, knots, weights = None))]
    fn bspline(
        py: Python<'_>,
        poles: Vec<[f64; 3]>,
        knots: Vec<f64>,
        weights: Option<Vec<f64>>,
    ) -> PyResult<Curve> {
        detach(py, || {
            let rec = match weights {
                None => Record::Spline {
                    knots,
                    points: poles,
                },
                Some(w) => {
                    if w.len() != poles.len() || !w.iter().all(|x| x.is_finite() && *x > 0.0) {
                        return Err(argument("bspline"));
                    }
                    Record::RationalSpline {
                        knots,
                        homogeneous: poles
                            .iter()
                            .zip(&w)
                            .map(|(p, w)| [p[0] * w, p[1] * w, p[2] * w, *w])
                            .collect(),
                    }
                }
            };
            let range = own_range(&rec).ok_or_else(|| argument("bspline"))?;
            checked(rec, range, "bspline")
        })
    }

    /// The Bezier curve with control points `poles` (two or more; the degree one less) and,
    /// when given, a positive weight for each, on `[0, 1]`.
    #[staticmethod]
    #[pyo3(signature = (poles, weights = None))]
    fn bezier(py: Python<'_>, poles: Vec<[f64; 3]>, weights: Option<Vec<f64>>) -> PyResult<Curve> {
        if poles.len() < 2 {
            return Err(argument("bezier").into_py(py));
        }
        let n = poles.len();
        let knots: Vec<f64> = std::iter::repeat_n(0.0, n)
            .chain(std::iter::repeat_n(1.0, n))
            .collect();
        Curve::bspline(py, poles, knots, weights)
    }

    /// The clamped B-spline of `degree` with `points` as its control points on uniform knots
    /// over `[0, 1]` ([`ops_curve::cv_curve`]).
    #[staticmethod]
    #[pyo3(signature = (points, degree = 3))]
    fn cv_curve(py: Python<'_>, points: Vec<[f64; 3]>, degree: usize) -> PyResult<Curve> {
        detach(py, || {
            let c = ops_curve::cv_curve(&points, degree).kernel("cv_curve")?;
            whole(c, "cv_curve")
        })
    }

    /// The clamped B-spline of `degree` through `points` in order, on `[0, 1]` with
    /// chord-length parameters, leaving along `start_tangent` and arriving along `end_tangent`
    /// where given ([`curve_fit::ep_curve_with_ends`]): `(curve, bound)`, the bound the
    /// kernel's certified distance by which the curve can miss a point.
    #[staticmethod]
    #[pyo3(signature = (points, degree = 3, start_tangent = None, end_tangent = None))]
    fn interpolate(
        py: Python<'_>,
        points: Vec<[f64; 3]>,
        degree: usize,
        start_tangent: Option<[f64; 3]>,
        end_tangent: Option<[f64; 3]>,
    ) -> PyResult<(Curve, f64)> {
        detach(py, || {
            let (c, bound) =
                curve_fit::ep_curve_with_ends(&points, degree, start_tangent, end_tangent)
                    .kernel("interpolate")?;
            Ok((whole(c, "interpolate")?, bound))
        })
    }

    /// A clamped spline of `degree` within `tolerance` of the spline through `points` (the
    /// interpolating spline refitted with as few spans as the tolerance allows,
    /// [`curve_fit::rebuild_within`]): `(curve, bound)`, the bound the kernel's certified
    /// distance of the fit from the interpolating spline.
    #[staticmethod]
    #[pyo3(signature = (points, tolerance, degree = 3))]
    fn approximate(
        py: Python<'_>,
        points: Vec<[f64; 3]>,
        tolerance: f64,
        degree: usize,
    ) -> PyResult<(Curve, f64)> {
        detach(py, || {
            let (c, _) =
                curve_fit::ep_curve(&points, degree.min(points.len().saturating_sub(1)).max(1))
                    .kernel("approximate")?;
            let (fit, bound) = curve_fit::rebuild_within(&c, degree, tolerance, None, None)
                .kernel("approximate")?;
            Ok((whole(fit, "approximate")?, bound))
        })
    }

    /// A helix about the z axis from the origin (on the +x side at height 0) to `height`,
    /// `turns` turns, its radius `radius` at the base and `end_radius` (default `radius`) at
    /// the top, right-handed unless `right_handed` is false: the kernel's cubic B-spline
    /// within `tolerance` of the exact helix (`create_helix`), then moved by `placement`.
    #[staticmethod]
    #[pyo3(signature = (height, radius, turns, end_radius = None, right_handed = true,
                        tolerance = 1e-6, placement = None))]
    #[allow(clippy::too_many_arguments)]
    fn helix(
        py: Python<'_>,
        height: f64,
        radius: f64,
        turns: f64,
        end_radius: Option<f64>,
        right_handed: bool,
        tolerance: f64,
        placement: Option<[[f64; 4]; 4]>,
    ) -> PyResult<Curve> {
        use solidcore::primitive::api_curves::{create_helix, HelixParams};
        let m = placement.map(place::from_python);
        detach(py, || {
            let params = HelixParams {
                origin: Point3::new(0.0, 0.0, 0.0),
                height,
                radius_start: radius,
                radius_end: end_radius.unwrap_or(radius),
                num_turns: turns,
                right_handed,
                tolerance,
            };
            let made = run("helix", |k| {
                let c = KCurve::from(create_helix(&params)?);
                record_from_kernel(k, &c)
            })
            .kernel("helix")?
            .ok_or_else(|| argument("helix"))?;
            let rec = solidcore_convert::record_curve(made.0).map_err(|_| argument("helix"))?;
            let rec = match m {
                Some(m) => ops_curve::transform(&rec, &m).kernel("helix")?,
                None => rec,
            };
            whole(rec, "helix")
        })
    }

    /// The parabola `center + f t^2 x_dir + 2 f t y_dir` (focal length `f`, unit square axes)
    /// over `t` in `[t0, t1]`: the kernel's parabola (`Parabola`), as its exact rational
    /// quadratic.
    #[staticmethod]
    fn parabola(
        py: Python<'_>,
        center: [f64; 3],
        x_dir: [f64; 3],
        y_dir: [f64; 3],
        focal_length: f64,
        t0: f64,
        t1: f64,
    ) -> PyResult<Curve> {
        use solidcore::curve::parabola::Parabola;
        detach(py, || {
            if !(focal_length.is_finite()
                && focal_length > 0.0
                && t0.is_finite()
                && t1.is_finite()
                && t0 < t1)
            {
                return Err(argument("parabola"));
            }
            let made = run("parabola", |k| {
                let p = Parabola::new(
                    v3k(center),
                    vk(x_dir),
                    vk(y_dir),
                    Extent1d::from_min_max(t0, t1),
                    focal_length,
                    3,
                );
                record_from_kernel(k, &KCurve::from(p))
            })
            .kernel("parabola")?
            .ok_or_else(|| argument("parabola"))?;
            let rec = solidcore_convert::record_curve(made.0).map_err(|_| argument("parabola"))?;
            whole(rec, "parabola")
        })
    }

    /// The branch `center + a cosh t x_dir + b sinh t y_dir` of the hyperbola with semi-axes
    /// `major_radius` (`a`) and `minor_radius` (`b`) over `t` in `[t0, t1]`: the kernel's
    /// hyperbola (`Hyperbola`), as its exact rational quadratic.
    #[staticmethod]
    #[allow(clippy::too_many_arguments)]
    fn hyperbola(
        py: Python<'_>,
        center: [f64; 3],
        x_dir: [f64; 3],
        y_dir: [f64; 3],
        major_radius: f64,
        minor_radius: f64,
        t0: f64,
        t1: f64,
    ) -> PyResult<Curve> {
        use solidcore::curve::hyperbola::Hyperbola;
        detach(py, || {
            if !(major_radius > 0.0
                && minor_radius > 0.0
                && t0.is_finite()
                && t1.is_finite()
                && t0 < t1)
            {
                return Err(argument("hyperbola"));
            }
            let made = run("hyperbola", |k| {
                let h = Hyperbola::new(
                    v3k(center),
                    vk(x_dir),
                    vk(y_dir),
                    Extent1d::from_min_max(t0, t1),
                    major_radius,
                    minor_radius,
                    3,
                );
                record_from_kernel(k, &KCurve::from(h))
            })
            .kernel("hyperbola")?
            .ok_or_else(|| argument("hyperbola"))?;
            let rec = solidcore_convert::record_curve(made.0).map_err(|_| argument("hyperbola"))?;
            whole(rec, "hyperbola")
        })
    }

    /// The polyline through `points` (two or more), segment `i` on `[i, i + 1]`.
    #[staticmethod]
    fn polyline(py: Python<'_>, points: Vec<[f64; 3]>) -> PyResult<Curve> {
        detach(py, || {
            if points.len() < 2 {
                return Err(argument("polyline"));
            }
            let last = (points.len() - 1) as f64;
            checked(Record::Polyline { points }, [0.0, last], "polyline")
        })
    }

    // ---- edits ----------------------------------------------------------------------------

    /// The same curve over `[t0, t1]` of its parameter (inside the record's domain; on a
    /// circle or ellipse at most one turn).
    fn trimmed(&self, py: Python<'_>, t0: f64, t1: f64) -> PyResult<Curve> {
        let rec = self.record().clone();
        detach(py, || checked(rec, [t0, t1], "trimmed"))
    }

    /// The two pieces of the curve either side of parameter `t` (strictly inside the
    /// interval).
    fn split_at(&self, py: Python<'_>, t: f64) -> PyResult<(Curve, Curve)> {
        let rec = self.record().clone();
        let [t0, t1] = self.bounds();
        detach(py, || {
            if !(t > t0 && t < t1) {
                return Err(argument("split_at"));
            }
            Ok((
                checked(rec.clone(), [t0, t], "split_at")?,
                checked(rec, [t, t1], "split_at")?,
            ))
        })
    }

    /// The same points run the other way: the curve's start is its end.
    fn reversed(&self, py: Python<'_>) -> PyResult<Curve> {
        let held = (self.record().clone(), self.bounds());
        detach(py, || {
            let (rec, iv) = reversed_record(&held, "reversed")?;
            checked(rec, iv, "reversed")
        })
    }

    /// The curve as a spline or rational spline whose domain is its interval, the same points
    /// ([`nurbs_over`]): a spline cut by the kernel's knot insertion, a conic or polyline the
    /// kernel's exact NURBS form.
    fn to_nurbs(&self, py: Python<'_>) -> PyResult<Curve> {
        let held = (self.record().clone(), self.bounds());
        detach(py, || {
            let c = nurbs_over(&held, "to_nurbs")?;
            whole(c, "to_nurbs")
        })
    }

    /// The curve made longer by `length` at `at` (`"start"`, `"end"` or `"both"`), continued
    /// `"linear"` (a straight piece along the end tangent) or `"natural"` (the end span's own
    /// polynomial): the kernel's extension of its NURBS form ([`ops_curve::extend_curve`]).
    #[pyo3(signature = (length, at = "end", how = "linear"))]
    fn extended(&self, py: Python<'_>, length: f64, at: &str, how: &str) -> PyResult<Curve> {
        let held = (self.record().clone(), self.bounds());
        let at = match at {
            "start" => ops_curve::CurveEndAt::Start,
            "end" => ops_curve::CurveEndAt::End,
            "both" => ops_curve::CurveEndAt::Both,
            _ => return Err(argument("extended").into_py(py)),
        };
        let how = match how {
            "linear" => ops_curve::CurveExtension::Linear,
            "natural" => ops_curve::CurveExtension::Natural,
            _ => return Err(argument("extended").into_py(py)),
        };
        detach(py, || {
            let c = nurbs_over(&held, "extended")?;
            let e = ops_curve::extend_curve(&c, at, length, how).kernel("extended")?;
            whole(e, "extended")
        })
    }

    /// This curve and `other` joined end to end into one spline where an end of one meets an
    /// end of the other within `tolerance` ([`ops_curve::join_curves`]).
    #[pyo3(signature = (other, tolerance = 1e-6))]
    fn joined(&self, py: Python<'_>, other: PyRef<'_, Curve>, tolerance: f64) -> PyResult<Curve> {
        let a = (self.record().clone(), self.bounds());
        let b = (other.record().clone(), other.bounds());
        detach(py, || {
            let (a, b) = (nurbs_over(&a, "joined")?, nurbs_over(&b, "joined")?);
            let j = ops_curve::join_curves(&a, &b, tolerance).kernel("joined")?;
            whole(j, "joined")
        })
    }

    /// The curve offset `distance` in its own plane to `side` (`"left"` or `"right"` of its
    /// direction, seen down the plane's normal): the kernel's trimmed offset, its pieces
    /// splines within `tolerance`, each measured against `distance` by the kernel
    /// ([`ops_curve::offset_planar`]): `(pieces, normal, deviation)`, the normal the kernel's
    /// plane of the curve that `side` is seen down (either way up), the deviation the largest
    /// measured. A straight curve spans no plane and is refused; offset it as a
    /// [`crate::wire::Wire`] with a normal.
    #[pyo3(signature = (distance, side = "left", tolerance = 1e-6))]
    fn offset_planar(
        &self,
        py: Python<'_>,
        distance: f64,
        side: &str,
        tolerance: f64,
    ) -> PyResult<(Vec<Curve>, Point, f64)> {
        let held = (self.record().clone(), self.bounds());
        let side = side_of(side, "offset_planar").map_err(|e| e.into_py(py))?;
        detach(py, || {
            let c = bounded(&held, "offset_planar")?;
            let made =
                ops_curve::offset_planar(&c, distance, side, tolerance).kernel("offset_planar")?;
            let pieces = made
                .curves
                .into_iter()
                .map(|c| whole(c, "offset_planar"))
                .collect::<KResult<Vec<_>>>()?;
            Ok((pieces, tup(made.normal), made.deviation))
        })
    }

    // ---- queries --------------------------------------------------------------------------

    /// Whether the curve's ends are within `tolerance` of each other.
    #[pyo3(signature = (tolerance = 1e-6))]
    fn is_closed(&self, py: Python<'_>, tolerance: f64) -> PyResult<bool> {
        let held = (self.record().clone(), self.bounds());
        detach(py, || {
            let [a, b] = ends_of(&held, "is_closed")?;
            Ok(distance(a, b) <= tolerance)
        })
    }

    /// The curve's axis-aligned bounding box over its interval, `(min, max)`: the kernel's
    /// tight box (`calculate_tight_bounding_box`).
    fn bounding_box(&self, py: Python<'_>) -> PyResult<(Point, Point)> {
        let held = (self.record().clone(), self.bounds());
        detach(py, || curve_box(&held))
    }

    /// The plane the curve lies in, `(origin, unit normal)`, certified by the kernel
    /// ([`solidcore_ops::curve_plane::plane_of`]); `None` for a curve in no one plane or in
    /// many (a straight one).
    fn plane(&self, py: Python<'_>) -> PyResult<Option<(Point, Point)>> {
        let held = (self.record().clone(), self.bounds());
        detach(py, || {
            let c = bounded(&held, "plane")?;
            Ok(
                solidcore_ops::curve_plane::plane_of(std::slice::from_ref(&c))
                    .kernel("plane")?
                    .map(|p| (tup(p.origin), tup(p.normal))),
            )
        })
    }

    /// The arc length over the interval and, at each of `fractions` of it (clamped to
    /// `[0, 1]`), `(point, unit tangent or None, parameter)`
    /// ([`ops_curve::samples_at_fractions`]).
    fn samples_at_fractions(
        &self,
        py: Python<'_>,
        fractions: Vec<f64>,
    ) -> PyResult<(f64, Vec<Sample>)> {
        let (rec, iv) = (self.record().clone(), self.bounds());
        detach(py, || {
            let (length, samples) = ops_curve::samples_at_fractions(&rec, Some(iv), &fractions)
                .kernel("samples_at_fractions")?;
            Ok((
                length,
                samples
                    .into_iter()
                    .map(|s| (tup(s.point), s.tangent.map(tup), s.parameter))
                    .collect(),
            ))
        })
    }

    /// How far this curve strays from `other`: `samples` stations at even steps of this
    /// curve's parameter, each dropped on `other` ([`ops_curve::curve_deviation`], both as their
    /// exact NURBS forms over their intervals): `(largest distance, where on this curve, its
    /// foot on other, certified bound or None)`.
    #[pyo3(signature = (other, samples = 33))]
    fn deviation(
        &self,
        py: Python<'_>,
        other: PyRef<'_, Curve>,
        samples: usize,
    ) -> PyResult<(f64, Point, Point, Option<f64>)> {
        let a = (self.record().clone(), self.bounds());
        let b = (other.record().clone(), other.bounds());
        detach(py, || {
            let (a, b) = (nurbs_over(&a, "deviation")?, nurbs_over(&b, "deviation")?);
            let d = ops_curve::curve_deviation(&a, &b, samples).kernel("deviation")?;
            Ok((d.max, tup(d.at), tup(d.to), d.bound))
        })
    }

    /// Where this curve crosses `other`, both over their intervals, within `tolerance`, in
    /// order along this curve: `(t_self, t_other, point)` ([`ops_curve::crossings`]; seen
    /// along `along` when given, for curves in different planes). An overlap is given by its
    /// start.
    #[pyo3(signature = (other, tolerance = 1e-7, along = None))]
    fn intersections(
        &self,
        py: Python<'_>,
        other: PyRef<'_, Curve>,
        tolerance: f64,
        along: Option<[f64; 3]>,
    ) -> PyResult<Vec<(f64, f64, Point)>> {
        let a = (self.record().clone(), self.bounds());
        let b = (other.record().clone(), other.bounds());
        detach(py, || crossings_of(&a, &b, along, tolerance))
    }

    /// Where the curve meets the plane through `origin` with unit axes `x_dir` and `y_dir`:
    /// `(in_plane, points, parts)` ([`ops_curve::plane_section`]). `in_plane` says the curve
    /// lies in the plane over its whole interval; `points` are the isolated crossings in the
    /// plane's own `(x, y)` coordinates; `parts` are the parameter intervals lying in it.
    fn plane_intersections(
        &self,
        py: Python<'_>,
        origin: [f64; 3],
        x_dir: [f64; 3],
        y_dir: [f64; 3],
    ) -> PyResult<PlaneMeeting> {
        let (rec, iv) = (self.record().clone(), self.bounds());
        detach(py, || {
            let v = |a: [f64; 3]| solidcore_record::Vec3::new(a[0], a[1], a[2]);
            let plane = solidcore_record::Plane {
                origin: v(origin),
                x: v(x_dir),
                y: v(y_dir),
            };
            // a line's record parameter runs past its two points; the section takes it whole
            let (rec, iv) = match rec {
                Record::Line { .. } => (bounded(&(rec, iv), "plane_intersections")?, [0.0, 1.0]),
                r => (r, iv),
            };
            match ops_curve::plane_section(&rec, iv, &plane).kernel("plane_intersections")? {
                ops_curve::PlaneSection::InPlane => Ok((true, vec![], vec![])),
                ops_curve::PlaneSection::Meets { points, in_plane } => Ok((
                    false,
                    points.iter().map(|p| (p.x, p.y)).collect(),
                    in_plane
                        .iter()
                        .map(|p| (p.interval[0], p.interval[1]))
                        .collect(),
                )),
            }
        })
    }

    /// The curve projected onto record face `face` of `body`: along `direction` when given
    /// ([`solidcore_ops::sweep::project_curves`]), else dropped square to the face's surface
    /// ([`solidcore_ops::sweep::drop_curves`]), each piece within `tolerance`, as curves over
    /// their intervals. The face's trims do not cut a dropped curve.
    #[pyo3(signature = (body, face, direction = None, tolerance = 1e-6))]
    fn project_to_face(
        &self,
        py: Python<'_>,
        body: Py<Body>,
        face: usize,
        direction: Option<[f64; 3]>,
        tolerance: f64,
    ) -> PyResult<Vec<Curve>> {
        let held = (self.record().clone(), self.bounds());
        detach(py, || {
            let b = body.get();
            let r = b.resolved()?;
            let topo = r.topo()?;
            let c = sweep_curve(&held, "project_to_face")?;
            let pieces = match direction {
                Some(d) => solidcore_ops::sweep::project_curves(
                    &r.body,
                    &topo.order,
                    face,
                    &[c],
                    d,
                    tolerance,
                ),
                None => {
                    solidcore_ops::sweep::drop_curves(&r.body, &topo.order, face, &[c], tolerance)
                }
            }
            .kernel("project_to_face")?;
            pieces
                .into_iter()
                .map(|(c, iv)| {
                    let c = from_sweep(&c, "project_to_face")?;
                    checked(c.record().clone(), iv, "project_to_face")
                })
                .collect()
        })
    }
}

fn v3k(p: [f64; 3]) -> Point3 {
    Point3::new(p[0], p[1], p[2])
}

fn vk(p: [f64; 3]) -> Vec3 {
    Vec3::new(p[0], p[1], p[2])
}

/// The tight bounding box of `held`, the kernel's.
pub(crate) fn curve_box(held: &Held) -> KResult<(Point, Point)> {
    let ec = solidcore_convert::curve(&held.0).map_err(|_| argument("bounding_box"))?;
    let iv = held.1;
    run("curve_bounding_box", |k| {
        let made = from_parameters(k, &ec, iv)?;
        let b = made.curve.calculate_tight_bounding_box(k, &made.interval)?;
        Ok(Some((
            (b.min.x, b.min.y, b.min.z),
            (b.max.x, b.max.y, b.max.z),
        )))
    })
    .kernel("bounding_box")?
    .ok_or_else(|| argument("bounding_box"))
}

/// The crossings of `a` and `b` over their intervals: the kernel's crossings of the two curves
/// as bounded records (lines as their segments; arcs and part-splines as their exact NURBS
/// forms), each point's parameter on `a` and `b` the kernel's nearest point of the curve over
/// its interval.
pub(crate) fn crossings_of(
    a: &Held,
    b: &Held,
    along: Option<[f64; 3]>,
    tolerance: f64,
) -> KResult<Vec<(f64, f64, Point)>> {
    const OP: &str = "intersections";
    // every record but a line has a range that holds its interval (a line's is its segment)
    let filter_only = |h: &Held| !matches!(h.0, Record::Line { .. });
    // a periodic or bounded record whose range holds the interval: crossings of the whole
    // record, kept where on the interval (parameters are the record's own)
    let (ra, rb) = (
        if filter_only(a) {
            a.0.clone()
        } else {
            bounded(a, OP)?
        },
        if filter_only(b) {
            b.0.clone()
        } else {
            bounded(b, OP)?
        },
    );
    let found = ops_curve::crossings(&ra, &rb, along, tolerance).kernel(OP)?;
    let periodic = |h: &Held| matches!(h.0, Record::Circle { .. } | Record::Ellipse { .. });
    let mut out = Vec::new();
    for c in found {
        let ta = if filter_only(a) {
            if !on_interval(c.a, a.1, periodic(a)) {
                continue;
            }
            c.a
        } else {
            nearest_parameter(a, c.on_a, OP)?
        };
        let tb = if filter_only(b) {
            if !on_interval(c.b, b.1, periodic(b)) {
                continue;
            }
            c.b
        } else {
            nearest_parameter(b, c.on_b, OP)?
        };
        out.push((ta, tb, tup(c.on_a)));
    }
    Ok(out)
}

/// The parameter of `held`'s point nearest `p` over its interval.
pub(crate) fn nearest_parameter(held: &Held, p: [f64; 3], operation: &str) -> KResult<f64> {
    ops_curve::closest_point_over(&held.0, held.1, p, 1e-9)
        .kernel(operation)?
        .map(|c| c.parameter)
        .ok_or_else(|| argument(operation))
}
