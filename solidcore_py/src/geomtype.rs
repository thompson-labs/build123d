//! What a face's surface or an edge's curve is: recognised, not read from storage.
//!
//! A face stored as an analytic surface (a plane, cylinder, cone, sphere or torus label) is that
//! surface, with the kernel's numbers for it ([`solidcore_ops::datum`]); a round whose definition
//! is a torus is that torus. A face stored any other way (a B-spline, a NURBS form of a
//! revolution, a blend's net) is handed to the kernel's recogniser
//! ([`solidcore::surface::recognise::analytic_of`]), which proves the analytic surface on it
//! exactly or within the tolerance asked. Edges are read the same way: a line, circle or ellipse
//! label is that curve, and a spline is tested by the kernel for a line
//! ([`solidcore::geom::datum::curve::line_of`]) and for a line or circle it is exactly
//! (`create_analytic_curve`). What no test recognises is reported as stored, with `source`
//! `"storage"`.

use pyo3::prelude::*;
use solidcore::curve::from_parameters::{from_parameters, record_of};
use solidcore::geom::datum as kd;
use solidcore::surface::face_surface::face_surface;
use solidcore::surface::implicit::Implicit;
use solidcore::surface::recognise::analytic_of;
use solidcore_ops::datum::{self, Analytic, DatumRefusal};
use solidcore_ops::session::run;
use solidcore_ops::Error;
use solidcore_record::brep::{Curve, Surface};

use crate::body::Topo;
use crate::errors::{argument, failure, KResult, Kernel};

/// What a face's surface is.
///
/// `kind` is one of `"plane"`, `"cylinder"`, `"cone"`, `"sphere"`, `"torus"`, `"bspline"`,
/// `"revolution"`, `"blend"`, `"sweep"` or `"other"`. The numbers that kind has are set, the
/// others are `None`:
///
/// - plane: `origin` (a point of it), `axis` (its unit normal, the surface's natural one)
/// - cylinder: `origin` (a point of the axis), `axis`, `radius`
/// - cone: `origin` (a point of the axis), `axis`, `radius` (at `origin`), `half_angle`
///   (radians; the radius grows by `tan(half_angle)` per unit along `axis`), `apex` when known
/// - sphere: `origin` (the centre), `radius`
/// - torus: `origin` (the centre), `axis`, `radius` (major), `minor_radius`
///
/// `x_axis` is the stored frame's reference direction where the storage has one.
/// `source` is `"label"` (stored as that surface), `"definition"` (a blend whose definition is
/// that surface), `"recognised"` (proved by the kernel's recogniser on the stored NURBS) or
/// `"storage"` (not recognised: `kind` is how it is stored). `exact` is false only for a
/// recognition that holds within `tolerance` but not to rounding. `stored` names the storage.
#[pyclass(frozen, module = "solidcore_py", get_all)]
#[derive(Clone, Debug, Default)]
pub struct SurfaceType {
    kind: &'static str,
    source: &'static str,
    exact: bool,
    stored: &'static str,
    origin: Option<[f64; 3]>,
    axis: Option<[f64; 3]>,
    x_axis: Option<[f64; 3]>,
    radius: Option<f64>,
    minor_radius: Option<f64>,
    half_angle: Option<f64>,
    apex: Option<[f64; 3]>,
    /// Why the kernel's recogniser could not run, when it failed.
    recognition_error: Option<String>,
}

#[pymethods]
impl SurfaceType {
    fn __repr__(&self) -> String {
        format!(
            "<SurfaceType {} ({}, stored {}{})>",
            self.kind,
            self.source,
            self.stored,
            if self.exact { "" } else { ", within tolerance" }
        )
    }
}

/// What an edge's curve is.
///
/// `kind` is one of `"line"`, `"circle"`, `"ellipse"`, `"bspline"`, `"polyline"`,
/// `"intersection"` or `"other"`. The numbers that kind has are set:
///
/// - line: `origin` (a point of it), `direction` (unit)
/// - circle: `origin` (the centre), `axis` (unit normal; the curve runs counter-clockwise about
///   it), `radius`, `x_axis` (where the stored frame has one)
/// - ellipse: `origin` (the centre), `axis`, `x_axis` (the major radius's direction),
///   `radius` (along `x_axis`), `minor_radius`
///
/// `source`, `exact` and `stored` read as on [`SurfaceType`].
#[pyclass(frozen, module = "solidcore_py", get_all)]
#[derive(Clone, Debug, Default)]
pub struct CurveType {
    kind: &'static str,
    source: &'static str,
    exact: bool,
    stored: &'static str,
    origin: Option<[f64; 3]>,
    direction: Option<[f64; 3]>,
    axis: Option<[f64; 3]>,
    x_axis: Option<[f64; 3]>,
    radius: Option<f64>,
    minor_radius: Option<f64>,
    /// Why the kernel's recogniser could not run, when it failed.
    recognition_error: Option<String>,
}

#[pymethods]
impl CurveType {
    fn __repr__(&self) -> String {
        format!(
            "<CurveType {} ({}, stored {})>",
            self.kind, self.source, self.stored
        )
    }
}

/// How a surface is stored, by name.
pub(crate) fn surface_storage(s: &Surface) -> &'static str {
    match s {
        Surface::Plane { .. } | Surface::PlaneThrough { .. } => "plane",
        Surface::Cylinder { .. } => "cylinder",
        Surface::Cone { .. } => "cone",
        Surface::Sphere { .. } => "sphere",
        Surface::Torus { .. } => "torus",
        Surface::BallPatch { .. } => "ball_patch",
        Surface::Spline { .. } => "bspline",
        Surface::RationalSpline { .. } => "rational_bspline",
        Surface::PlacedRevolution { .. } => "revolution",
        Surface::Blend { .. } => "blend",
        Surface::Sweep { .. } => "sweep",
    }
}

/// How a curve is stored, by name.
pub(crate) fn curve_storage(c: &Curve) -> &'static str {
    match c {
        Curve::Line { .. } => "line",
        Curve::Circle { .. } => "circle",
        Curve::Ellipse { .. } => "ellipse",
        Curve::Polyline { .. } => "polyline",
        Curve::Spline { .. } => "bspline",
        Curve::RationalSpline { .. } => "rational_bspline",
        Curve::SurfaceIntersection { .. } => "intersection",
    }
}

/// The kind a surface is reported as when nothing recognises it.
fn stored_kind(s: &Surface) -> &'static str {
    match s {
        Surface::Spline { .. } | Surface::RationalSpline { .. } => "bspline",
        Surface::PlacedRevolution { .. } => "revolution",
        Surface::Blend { .. } => "blend",
        Surface::Sweep { .. } => "sweep",
        _ => "other",
    }
}

fn frame_x(s: &Surface) -> Option<[f64; 3]> {
    match s {
        Surface::Cylinder { frame, .. }
        | Surface::Cone { frame, .. }
        | Surface::Sphere { frame, .. }
        | Surface::Torus { frame, .. } => Some(frame.x_axis),
        Surface::Plane { u_axis, .. } => Some(*u_axis),
        _ => None,
    }
}

fn from_analytic(a: Analytic, t: &mut SurfaceType) {
    match a {
        Analytic::Plane { point, normal } => {
            t.kind = "plane";
            t.origin = Some(point);
            t.axis = Some(normal);
        }
        Analytic::Cylinder {
            origin,
            axis,
            radius,
        } => {
            t.kind = "cylinder";
            t.origin = Some(origin);
            t.axis = Some(axis);
            t.radius = Some(radius);
        }
        Analytic::Cone {
            apex,
            axis,
            half_angle,
        } => {
            t.kind = "cone";
            t.apex = Some(apex);
            t.origin = Some(apex);
            t.axis = Some(axis);
            t.radius = Some(0.0);
            t.half_angle = Some(half_angle);
        }
        Analytic::Sphere { centre, radius } => {
            t.kind = "sphere";
            t.origin = Some(centre);
            t.radius = Some(radius);
        }
        Analytic::Torus {
            centre,
            axis,
            major,
            minor,
        } => {
            t.kind = "torus";
            t.origin = Some(centre);
            t.axis = Some(axis);
            t.radius = Some(major);
            t.minor_radius = Some(minor);
        }
    }
}

fn arr(v: solidcore::Vec3) -> [f64; 3] {
    [v.x, v.y, v.z]
}

fn from_implicit(i: Implicit, t: &mut SurfaceType) {
    match i {
        Implicit::Plane { origin, normal } => {
            t.kind = "plane";
            t.origin = Some(arr(origin));
            t.axis = Some(arr(normal));
        }
        Implicit::Cone {
            origin,
            axis,
            radius,
            tan_angle,
        } => {
            t.origin = Some(arr(origin));
            t.axis = Some(arr(axis));
            t.radius = Some(radius);
            if tan_angle == 0.0 {
                t.kind = "cylinder";
            } else {
                t.kind = "cone";
                // the kernel gives the angle's tangent; the angle is reported in radians
                t.half_angle = Some(tan_angle.atan());
            }
        }
        Implicit::Sphere { centre, radius } => {
            t.kind = "sphere";
            t.origin = Some(arr(centre));
            t.radius = Some(radius);
        }
        Implicit::Torus {
            centre,
            axis,
            major,
            minor,
        } => {
            t.kind = "torus";
            t.origin = Some(arr(centre));
            t.axis = Some(arr(axis));
            t.radius = Some(major);
            t.minor_radius = Some(minor);
        }
    }
}

/// The kernel's recognition of `nurbs` over `domain`, within `tol`.
fn recognise(
    nurbs: &Surface,
    domain: [[f64; 2]; 2],
    tol: f64,
) -> solidcore_ops::Result<Option<(Implicit, bool)>> {
    let label = solidcore_convert::surface(nurbs).map_err(|_| Error::Argument)?;
    run("recognise_surface", |k| {
        let made = face_surface(k, &label, None, domain, &[])?;
        Ok(analytic_of(k, &made.surface, tol)?.map(|r| (r.implicit, r.exact)))
    })
}

/// What face `index` of `topo`'s record is.
pub(crate) fn face_type(topo: &Topo, index: usize, tol: f64) -> KResult<SurfaceType> {
    if !(tol.is_finite() && tol >= 0.0) {
        return Err(argument("surface_type"));
    }
    let f = topo
        .record
        .faces
        .get(index)
        .ok_or_else(|| argument("surface_type"))?;
    let mut t = SurfaceType {
        stored: surface_storage(&f.surface),
        exact: true,
        x_axis: frame_x(&f.surface),
        ..SurfaceType::default()
    };
    match datum::face_analytic(&topo.record, index) {
        Ok(a) => {
            from_analytic(a, &mut t);
            t.source = if matches!(f.surface, Surface::Blend { .. }) {
                "definition"
            } else {
                "label"
            };
            // a stored cone's own numbers: a point of its axis and the radius there
            if let Surface::Cone {
                frame,
                radius_at_origin,
                ..
            } = &f.surface
            {
                t.origin = Some(frame.origin);
                t.radius = Some(*radius_at_origin);
            }
            return Ok(t);
        }
        Err(Error::Datum(DatumRefusal::NotAnalytic { .. })) => {}
        // a procedural surface (a sweep's) the datum reader can't take: read
        // from its storage below like any other unlabelled surface
        Err(Error::Argument) if matches!(f.surface, Surface::Sweep { .. }) => {}
        Err(e) => return Err(failure("surface_type", e)),
    }
    t.kind = stored_kind(&f.surface);
    t.source = "storage";
    match recognise(f.parameters(), f.domain, tol) {
        Ok(Some((implicit, exact))) => {
            from_implicit(implicit, &mut t);
            t.source = "recognised";
            t.exact = exact;
            t.x_axis = None;
        }
        Ok(None) => {}
        Err(e) => t.recognition_error = Some(e.to_string()),
    }
    Ok(t)
}

/// What edge `index` of `topo`'s record is.
pub(crate) fn edge_type(topo: &Topo, index: usize, tol: f64) -> KResult<CurveType> {
    let e = topo
        .record
        .edges
        .get(index)
        .ok_or_else(|| argument("curve_type"))?;
    // a conic's label; otherwise the curve its parameter is on
    curve_type(&e.curve, e.interval, tol).or_else(|err| match e.nurbs.as_ref() {
        Some(n) => curve_type(n, e.interval, tol),
        None => Err(err),
    })
}

fn line_of(c: &Curve) -> solidcore_ops::Result<Option<([f64; 3], [f64; 3])>> {
    let ec = solidcore_convert::curve(c).map_err(|_| Error::Argument)?;
    run("recognise_line", |k| {
        let tol = kd::Tolerances::of_model(k);
        match kd::curve::line_of(&ec, &tol) {
            Ok(l) => Ok(Some((arr(l.origin), arr(l.direction)))),
            Err(e) if e.datum_failure().is_some() => Ok(None),
            Err(e) => Err(e),
        }
    })
}

/// The line or circle the kernel finds a spline exactly is over `interval`, as its record label.
fn analytic_curve(c: &Curve, interval: [f64; 2]) -> solidcore_ops::Result<Option<Curve>> {
    let ec = solidcore_convert::curve(c).map_err(|_| Error::Argument)?;
    run("recognise_curve", |k| {
        let made = from_parameters(k, &ec, interval)?;
        let Some(a) = made.curve.create_analytic_curve(k, &made.interval)? else {
            return Ok(None);
        };
        let back = match record_of(k, &a, &made.interval) {
            Ok(r) => r,
            Err(_) => record_of(k, &a, &a.natural_interval())?,
        };
        Ok(Some(back.curve))
    })
    .and_then(|c| match c {
        Some(c) => solidcore_convert::record_curve(c)
            .map(Some)
            .map_err(|_| Error::Argument),
        None => Ok(None),
    })
}

/// What a curve over `interval` is.
pub(crate) fn curve_type(c: &Curve, interval: [f64; 2], tol: f64) -> KResult<CurveType> {
    if !(tol.is_finite() && tol >= 0.0) {
        return Err(argument("curve_type"));
    }
    let mut t = CurveType {
        stored: curve_storage(c),
        exact: true,
        ..CurveType::default()
    };
    match c {
        Curve::Line { .. } => {
            let (origin, direction) = line_of(c)
                .kernel("curve_type")?
                .ok_or_else(|| argument("curve_type"))?;
            t.kind = "line";
            t.source = "label";
            t.origin = Some(origin);
            t.direction = Some(direction);
            return Ok(t);
        }
        Curve::Circle { frame, .. } => {
            let circle = datum::curve_circle(c).kernel("curve_type")?;
            t.kind = "circle";
            t.source = "label";
            t.origin = Some(circle.centre);
            t.axis = Some(circle.axis);
            t.radius = Some(circle.radius);
            t.x_axis = Some(frame.x_axis);
            return Ok(t);
        }
        Curve::Ellipse { frame, radii } => {
            let plane = datum::plane_from_axes(frame.origin, frame.x_axis, frame.y_axis)
                .kernel("curve_type")?;
            t.kind = "ellipse";
            t.source = "label";
            t.origin = Some(frame.origin);
            t.axis = Some(plane.normal);
            t.x_axis = Some(plane.x);
            t.radius = Some(radii[0]);
            t.minor_radius = Some(radii[1]);
            return Ok(t);
        }
        Curve::Polyline { .. } => {
            t.kind = "polyline";
        }
        Curve::Spline { .. } | Curve::RationalSpline { .. } => {
            t.kind = "bspline";
        }
        Curve::SurfaceIntersection { .. } => {
            t.kind = "intersection";
            t.source = "storage";
            return Ok(t);
        }
    }
    t.source = "storage";
    match line_of(c) {
        Ok(Some((origin, direction))) => {
            t.kind = "line";
            t.source = "recognised";
            t.origin = Some(origin);
            t.direction = Some(direction);
            return Ok(t);
        }
        Ok(None) => {}
        Err(e) => t.recognition_error = Some(e.to_string()),
    }
    match analytic_curve(c, interval) {
        Ok(Some(label @ (Curve::Line { .. } | Curve::Circle { .. }))) => {
            let mut r = curve_type(&label, interval, tol)?;
            r.source = "recognised";
            r.stored = t.stored;
            r.x_axis = None;
            return Ok(r);
        }
        Ok(_) => {}
        Err(e) => t.recognition_error = Some(e.to_string()),
    }
    Ok(t)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<SurfaceType>()?;
    m.add_class::<CurveType>()
}
