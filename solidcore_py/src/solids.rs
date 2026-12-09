//! Solids from profiles and the operations that change solids as a whole: extrude (drafted,
//! both ways), revolve, loft (ruled, with end conditions, to a point, along rails), sweep (frame
//! modes, controlled laws with twist and scale, stations, screw), thicken and offset, draft,
//! split and section, imprint, booleans with options, mirror and scale.
//!
//! Every construction is the kernel's ([`solidcore_ops::sweep`], [`solidcore_ops::offset`],
//! [`solidcore_ops::split`], [`solidcore_ops::boolean`]); the binding converts arguments, copies
//! operands and composes calls (two prisms fused for a drafted extrusion both ways). Angles are
//! radians throughout.

use pyo3::prelude::*;
use pyo3::types::PyTuple;
use solidcore_ops::body::Contract;
use solidcore_ops::eval_curve::ExactCurve;
use solidcore_ops::history::Made;
use solidcore_ops::offset;
use solidcore_ops::split::{self as ops_split, Tool};
use solidcore_ops::sweep::controlled::{self, ControlledSweep, Orientation, Piece};
use solidcore_ops::sweep::railed::{self, RailFit, RailLoft, RailSection};
use solidcore_ops::sweep::{
    self as ops_sweep, Affine, Curve as SweepCurve, DraftCorner, Ends, LoftEnd, LoftLeave,
    SweepFrame,
};
use solidcore_ops::{self as ops, affine, boolean as ops_boolean, prism, BooleanOp, Error};
use solidcore_record::brep::Surface;

use std::sync::Arc;

use crate::body::{Body, Topo};
use crate::curve::Curve;
use crate::curve_ext::Held;
use crate::errors::{argument, detach, failure, value_error, KResult, Kernel};
use crate::history::{self, operand, returned, Recorded};
use crate::op_args::{hold, sweep_curves, view_indices};
use crate::place;

pub(crate) fn corner_of(corner: &str) -> PyResult<DraftCorner> {
    match corner {
        "curvature" => Ok(DraftCorner::Curvature),
        "tangent" => Ok(DraftCorner::Tangent),
        "round" => Ok(DraftCorner::Round),
        _ => Err(value_error(
            "corner must be 'curvature', 'tangent' or 'round'",
        )),
    }
}

fn contract_of(proved: bool) -> Contract {
    if proved {
        Contract::Proved
    } else {
        Contract::Closed
    }
}

/// The extrusion of `curves`, as the binding's `extrude` makes it: `both` extrudes `distance`
/// to each side of the profile (one prism from the profile moved back, or with a draft two
/// drafted prisms fused).
#[allow(clippy::too_many_arguments)]
pub(crate) fn extrude_held(
    held: &[Held],
    direction: [f64; 3],
    distance: f64,
    taper: f64,
    corner: DraftCorner,
    cap: bool,
    both: bool,
    operation: &str,
) -> KResult<ops::Body> {
    if held.is_empty() {
        return Err(argument(operation));
    }
    let curves = sweep_curves(held, operation)?;
    if !both {
        return ops_sweep::extrude(&curves, direction, distance, taper, corner, cap)
            .kernel(operation);
    }
    if taper == 0.0 {
        let unit = affine::directed_unit(direction).ok_or_else(|| argument(operation))?;
        let back = affine::translation(unit.map(|x| -x * distance)).kernel(operation)?;
        let moved = held
            .iter()
            .map(|(c, i)| {
                Ok((
                    solidcore_ops::curve::transform(c, &back).kernel(operation)?,
                    *i,
                ))
            })
            .collect::<KResult<Vec<Held>>>()?;
        let curves = sweep_curves(&moved, operation)?;
        return ops_sweep::extrude(&curves, direction, 2.0 * distance, 0.0, corner, cap)
            .kernel(operation);
    }
    let up =
        ops_sweep::extrude(&curves, direction, distance, taper, corner, cap).kernel(operation)?;
    let down = ops_sweep::extrude(&curves, direction.map(|x| -x), distance, taper, corner, cap)
        .kernel(operation)?;
    if cap {
        ops_boolean::union_all(vec![up, down]).kernel(operation)
    } else {
        solidcore_ops::stitch::gather(&[&up, &down]).kernel(operation)
    }
}

/// The closed planar `profile` turned `angle` radians (up to a full turn) right-handed about
/// the axis through `origin` along `axis`.
#[pyfunction]
#[pyo3(signature = (profile, origin, axis, angle = std::f64::consts::TAU, *, cap = true))]
fn revolve(
    py: Python<'_>,
    profile: Vec<PyRef<'_, Curve>>,
    origin: [f64; 3],
    axis: [f64; 3],
    angle: f64,
    cap: bool,
) -> PyResult<Body> {
    let held = hold(&profile);
    detach(py, || {
        let curves = sweep_curves(&held, "revolve")?;
        ops_sweep::revolve(&curves, origin, axis, angle, cap)
            .kernel("revolve")
            .map(Body::from_ops)
    })
}

/// A loft end condition from Python: `None` or `("free",)`, `("square", weight, order)`,
/// `("drafted", angle, weight, order)`, or `("leave", angle, strength)`.
#[derive(Clone, Copy)]
enum End {
    Free,
    Square(LoftEnd),
    Leave(LoftLeave),
}

fn end_of(value: Option<&Bound<'_, PyAny>>) -> PyResult<End> {
    let Some(v) = value else {
        return Ok(End::Free);
    };
    if v.is_none() {
        return Ok(End::Free);
    }
    let t = v.cast::<PyTuple>().map_err(|_| {
        value_error("a loft end is None or a tuple: ('square', weight, order), ('drafted', angle, weight, order) or ('leave', angle, strength)")
    })?;
    let kind: String = t.get_item(0)?.extract()?;
    let f = |i: usize| -> PyResult<f64> { t.get_item(i)?.extract() };
    match (kind.as_str(), t.len()) {
        ("free", 1) => Ok(End::Free),
        ("square", 3) => Ok(End::Square(LoftEnd::Square {
            weight: f(1)?,
            order: t.get_item(2)?.extract()?,
        })),
        ("drafted", 4) => Ok(End::Square(LoftEnd::Drafted {
            angle: f(1)?,
            weight: f(2)?,
            order: t.get_item(3)?.extract()?,
        })),
        ("leave", 3) => Ok(End::Leave(LoftLeave {
            angle: f(1)?,
            strength: f(2)?,
        })),
        _ => Err(value_error(
            "a loft end is ('square', weight, order), ('drafted', angle, weight, order) or ('leave', angle, strength)",
        )),
    }
}

/// The loft through `sections` (each a closed loop of curves, in order): smooth (cubic across
/// the sections) unless `ruled` (straight between them), capped into a solid unless `cap` is
/// false. `start` and `end` condition how it leaves the first section and arrives at the last:
/// `("square", weight, order)` square to the section's plane (G1 to G3 with an extrusion of
/// it), `("drafted", angle, weight, order)` along its drafted extrusion, or
/// `("leave", angle, strength)` the free loft's direction there turned and scaled.
#[pyfunction]
#[pyo3(signature = (sections, *, ruled = false, cap = true, start = None, end = None))]
fn loft(
    py: Python<'_>,
    sections: Vec<Vec<PyRef<'_, Curve>>>,
    ruled: bool,
    cap: bool,
    start: Option<Bound<'_, PyAny>>,
    end: Option<Bound<'_, PyAny>>,
) -> PyResult<Body> {
    let ends = [end_of(start.as_ref())?, end_of(end.as_ref())?];
    let held: Vec<Vec<Held>> = sections.iter().map(|s| hold(s)).collect();
    detach(py, || {
        let secs = held
            .iter()
            .map(|s| sweep_curves(s, "loft"))
            .collect::<KResult<Vec<_>>>()?;
        let degree = if ruled { 1 } else { 3 };
        match ends {
            [End::Free, End::Free] => ops_sweep::loft(&secs, degree, cap),
            [End::Leave(_) | End::Free, End::Leave(_) | End::Free] => {
                let leave = |e: End| match e {
                    End::Leave(l) => l,
                    _ => LoftLeave::default(),
                };
                ops_sweep::loft_leaving(&secs, degree, cap, [leave(ends[0]), leave(ends[1])])
            }
            [End::Square(_) | End::Free, End::Square(_) | End::Free] => {
                let square = |e: End| match e {
                    End::Square(l) => l,
                    _ => LoftEnd::Free,
                };
                ops_sweep::loft_with_ends(&secs, cap, [square(ends[0]), square(ends[1])])
            }
            _ => Err(Error::Refused {
                operation: "loft",
                reason: "a 'leave' end and a 'square' or 'drafted' end in one loft",
            }),
        }
        .kernel("loft")
        .map(Body::from_ops)
    })
}

/// A pyramid or cone from the planar `section` (one closed loop) to `apex`. With `stations`
/// (each as many curves as `section`, need not be planar) the loft runs through them first,
/// each row placed at `params` (increasing from 0 at `section` to 1 at the apex, one per row:
/// the section, each station, the apex).
#[pyfunction]
#[pyo3(signature = (section, apex, *, stations = None, params = None))]
fn loft_to_point(
    py: Python<'_>,
    section: Vec<PyRef<'_, Curve>>,
    apex: [f64; 3],
    stations: Option<Vec<Vec<PyRef<'_, Curve>>>>,
    params: Option<Vec<f64>>,
) -> PyResult<Body> {
    let first = hold(&section);
    let rest: Vec<Vec<Held>> = stations
        .as_ref()
        .map(|s| s.iter().map(|x| hold(x)).collect())
        .unwrap_or_default();
    detach(py, || {
        let base = sweep_curves(&first, "loft_to_point")?;
        if rest.is_empty() {
            return ops_sweep::loft_to_point(&base, apex)
                .kernel("loft_to_point")
                .map(Body::from_ops);
        }
        let mut all = vec![base];
        for s in &rest {
            all.push(sweep_curves(s, "loft_to_point")?);
        }
        let params = params.ok_or_else(|| argument("loft_to_point"))?;
        ops_sweep::loft_to_point_through(&all, apex, &params)
            .kernel("loft_to_point")
            .map(Body::from_ops)
    })
}

/// The loft through planar `sections` (each `(origin, normal, curves)`: a point of its plane,
/// the plane's normal and its closed loop) guided by one to sixteen `rails`, each guided edge
/// certified within `tolerance` of its rail (relative to the loft's size when `relative`).
/// `fit`: `"scale"` (evenly) or `"stretch"` (only across to the rail).
#[pyfunction]
#[pyo3(signature = (sections, rails, *, tolerance = 1e-4, relative = true, fit = "scale", cap = true))]
#[allow(clippy::type_complexity)]
fn loft_rails(
    py: Python<'_>,
    sections: Vec<([f64; 3], [f64; 3], Vec<PyRef<'_, Curve>>)>,
    rails: Vec<Vec<PyRef<'_, Curve>>>,
    tolerance: f64,
    relative: bool,
    fit: &str,
    cap: bool,
) -> PyResult<Body> {
    let fit = match fit {
        "scale" => RailFit::Scale,
        "stretch" => RailFit::Stretch,
        _ => return Err(value_error("fit must be 'scale' or 'stretch'")),
    };
    let held: Vec<([f64; 3], [f64; 3], Vec<Held>)> =
        sections.iter().map(|(o, n, c)| (*o, *n, hold(c))).collect();
    let rails: Vec<Vec<Held>> = rails.iter().map(|r| hold(r)).collect();
    detach(py, || {
        let secs = held
            .iter()
            .map(|(o, n, c)| {
                Ok(RailSection {
                    origin: *o,
                    normal: *n,
                    curves: sweep_curves(c, "loft_rails")?,
                })
            })
            .collect::<KResult<Vec<_>>>()?;
        let mut guide = Vec::new();
        for r in &rails {
            let c = sweep_curves(r, "loft_rails")?;
            match c.as_slice() {
                [one] => guide.push(one.clone()),
                _ => {
                    return Err(failure(
                        "loft_rails",
                        Error::Refused {
                            operation: "loft_rails",
                            reason: "a rail is one curve",
                        },
                    ))
                }
            }
        }
        let mut how = if relative {
            RailLoft::relative(tolerance)
        } else {
            RailLoft::new(tolerance)
        };
        how.fit = fit;
        how.cap = cap;
        railed::loft_rails(&secs, &guide, &how)
            .kernel("loft_rails")
            .map(Body::from_ops)
    })
}

fn frame_of(frame: &Bound<'_, PyAny>) -> PyResult<SweepFrame> {
    if let Ok(s) = frame.extract::<String>() {
        return match s.as_str() {
            "follow" | "rmf" => Ok(SweepFrame::Follow),
            "translate" | "fixed" => Ok(SweepFrame::Translate),
            _ => Err(value_error(
                "frame must be 'follow', 'translate' or an up direction (x, y, z)",
            )),
        };
    }
    let up: [f64; 3] = frame.extract().map_err(|_| {
        value_error("frame must be 'follow', 'translate' or an up direction (x, y, z)")
    })?;
    Ok(SweepFrame::Upright(up))
}

/// `profile` (closed loops, as drawn at the path's start) swept along `path` (curves end to
/// end). `frame`: `"follow"` turns it with the path (rotation-minimising), `"translate"` only
/// moves it, an up direction `(x, y, z)` keeps it upright about that direction (the auxiliary
/// direction of other kernels). `cap=False` leaves the walls as a sheet.
#[pyfunction]
#[pyo3(signature = (profile, path, *, frame = None, cap = true))]
fn sweep(
    py: Python<'_>,
    profile: Vec<PyRef<'_, Curve>>,
    path: Vec<PyRef<'_, Curve>>,
    frame: Option<Bound<'_, PyAny>>,
    cap: bool,
) -> PyResult<Body> {
    let frame = match frame {
        Some(f) if !f.is_none() => frame_of(&f)?,
        _ => SweepFrame::Follow,
    };
    let (p, a) = (hold(&profile), hold(&path));
    detach(py, || {
        let profile = sweep_curves(&p, "sweep")?;
        let path = sweep_curves(&a, "sweep")?;
        ops_sweep::sweep_placed(&profile, &path, frame, cap)
            .kernel("sweep")
            .map(|(b, _, _)| Body::from_ops(b))
    })
}

/// A path piece of a controlled sweep: a held line or circle arc, or a helix given by numbers.
enum PathItem {
    Curve(Held),
    Helix(Piece),
}

fn path_item(item: &Bound<'_, PyAny>) -> PyResult<PathItem> {
    if let Ok(c) = item.cast::<Curve>() {
        let c = c.borrow();
        return Ok(PathItem::Curve((c.record().clone(), c.bounds())));
    }
    let t = item.cast::<PyTuple>().map_err(|_| {
        value_error("a path piece is a Curve or ('helix', centre, axis, start, angle, rise)")
    })?;
    let kind: String = t.get_item(0)?.extract()?;
    if kind != "helix" || t.len() != 6 {
        return Err(value_error(
            "a path piece is a Curve or ('helix', centre, axis, start, angle, rise)",
        ));
    }
    Ok(PathItem::Helix(Piece::Helix {
        centre: t.get_item(1)?.extract()?,
        axis: t.get_item(2)?.extract()?,
        start: t.get_item(3)?.extract()?,
        angle: t.get_item(4)?.extract()?,
        rise: t.get_item(5)?.extract()?,
    }))
}

/// The pieces of a controlled sweep's path: a line between its ends, an arc from the curve's
/// start point (evaluated by the kernel) through its angle.
fn pieces(items: &[PathItem], operation: &str) -> KResult<Vec<Piece>> {
    let mut out = Vec::new();
    for item in items {
        match item {
            PathItem::Helix(p) => out.push(*p),
            PathItem::Curve((record, interval)) => {
                for c in SweepCurve::from_record(record, *interval).kernel(operation)? {
                    out.push(match c {
                        SweepCurve::Line { start, end } => Piece::Line { a: start, b: end },
                        SweepCurve::Arc {
                            center,
                            axis,
                            start,
                            end,
                            ..
                        } => {
                            let exact = ExactCurve::new(record).kernel(operation)?;
                            let p = exact
                                .point(interval[0])
                                .ok_or_else(|| argument(operation))?;
                            Piece::Arc {
                                centre: center,
                                axis,
                                start: [p.x, p.y, p.z],
                                angle: end - start,
                            }
                        }
                        SweepCurve::Nurbs { .. } => return Err(crate::errors::gap(
                            operation,
                            "a controlled sweep along a spline path (lines, arcs and helices only)",
                        )),
                    });
                }
            }
        }
    }
    Ok(out)
}

/// `profile` (closed loops in the plane square to `normal`) swept along `path` (lines, circle
/// arcs, or `('helix', centre, axis, start, angle, rise)` pieces, end to end, no corners) by
/// laws: `orientation` `"perpendicular"` (square to the path, rotation-minimising),
/// `"parallel"` (as drawn) or a direction fixing its turn; `twist` (radians over the path);
/// `end_scale`; up to two guide `rails` (one curve each) sizing it by `rail_fit`. Capped. With
/// `history`, also which faces were swept from which profile curve and which are the caps.
#[pyfunction]
#[pyo3(signature = (profile, normal, path, *, orientation = None, twist = 0.0, end_scale = 1.0, rails = None, rail_fit = "scale", history = false))]
#[allow(clippy::too_many_arguments)]
fn sweep_controlled(
    py: Python<'_>,
    profile: Vec<PyRef<'_, Curve>>,
    normal: [f64; 3],
    path: Vec<Bound<'_, PyAny>>,
    orientation: Option<Bound<'_, PyAny>>,
    twist: f64,
    end_scale: f64,
    rails: Option<Vec<PyRef<'_, Curve>>>,
    rail_fit: &str,
    history: bool,
) -> PyResult<Py<PyAny>> {
    let orientation = match orientation {
        None => Orientation::Perpendicular,
        Some(o) if o.is_none() => Orientation::Perpendicular,
        Some(o) => match o.extract::<String>() {
            Ok(s) if s == "perpendicular" => Orientation::Perpendicular,
            Ok(s) if s == "parallel" => Orientation::Parallel,
            Ok(_) => {
                return Err(value_error(
                    "orientation must be 'perpendicular', 'parallel' or a direction",
                ))
            }
            Err(_) => Orientation::Direction(o.extract()?),
        },
    };
    let rail_fit = match rail_fit {
        "scale" => controlled::RailFit::Scale,
        "stretch" => controlled::RailFit::Stretch,
        _ => return Err(value_error("rail_fit must be 'scale' or 'stretch'")),
    };
    let items = path.iter().map(path_item).collect::<PyResult<Vec<_>>>()?;
    let p = hold(&profile);
    let r = rails.as_ref().map(|r| hold(r)).unwrap_or_default();
    let (body, rec) = detach(py, || {
        let profile = sweep_curves(&p, "sweep_controlled")?;
        let path = pieces(&items, "sweep_controlled")?;
        let laws = ControlledSweep {
            orientation,
            twist,
            end_scale,
            rails: sweep_curves(&r, "sweep_controlled")?,
            rail_fit,
        };
        let (body, faces) = controlled::sweep_controlled(&profile, normal, &path, &laws)
            .kernel("sweep_controlled")?;
        let rec = if history {
            Some(history::swept(
                &body,
                &faces,
                profile.len(),
                "sweep_controlled",
            )?)
        } else {
            None
        };
        Ok((Body::from_ops(body), rec))
    })?;
    returned(py, Some(body), rec)
}

/// `profile` placed by each of `stations` (4×4 affine maps, `p' = M @ p`, applied to the
/// profile as drawn) and skinned through them: a multi-section sweep. `ends`: `"capped"`
/// (a solid), `"open"` (the walls) or `"joined"` (the last section on the first, closed round).
#[pyfunction]
#[pyo3(signature = (profile, stations, *, ends = "capped"))]
fn sweep_stations(
    py: Python<'_>,
    profile: Vec<PyRef<'_, Curve>>,
    stations: Vec<[[f64; 4]; 4]>,
    ends: &str,
) -> PyResult<Body> {
    let ends = match ends {
        "capped" => Ends::Capped,
        "open" => Ends::Open,
        "joined" => Ends::Joined,
        _ => return Err(value_error("ends must be 'capped', 'open' or 'joined'")),
    };
    let maps: Vec<Affine> = stations
        .iter()
        .map(|m| {
            let k = place::from_python(*m);
            let row = |i: usize| [k[i][0], k[i][1], k[i][2]];
            Affine {
                m: [row(0), row(1), row(2)],
                t: row(3),
            }
        })
        .collect();
    let p = hold(&profile);
    detach(py, || {
        let profile = sweep_curves(&p, "sweep_stations")?;
        ops_sweep::sweep_stations(&profile, &maps, ends)
            .kernel("sweep_stations")
            .map(Body::from_ops)
    })
}

/// The screw sweep of `profile` about the axis through `origin` along `axis`: `turns` turns
/// rising `pitch` each, the walls within `tolerance` of their screw surfaces, capped (a thread).
#[pyfunction]
#[pyo3(signature = (profile, origin, axis, pitch, turns, *, tolerance = 1e-6))]
fn screw_sweep(
    py: Python<'_>,
    profile: Vec<PyRef<'_, Curve>>,
    origin: [f64; 3],
    axis: [f64; 3],
    pitch: f64,
    turns: f64,
    tolerance: f64,
) -> PyResult<Body> {
    let p = hold(&profile);
    detach(py, || {
        let profile = sweep_curves(&p, "screw_sweep")?;
        ops_sweep::screw_sweep(&profile, origin, axis, pitch, turns, None, tolerance)
            .kernel("screw_sweep")
            .map(Body::from_ops)
    })
}

/// Run `edit` on a copy of `body` (tracked by the kernel's offset history when `tracked`).
fn offset_edit(
    py: Python<'_>,
    body: &Body,
    tracked: bool,
    made: Made<'_>,
    operation: &'static str,
    edit: impl FnOnce(&ops::Body, &ops::Order) -> ops::Result<()> + Send,
) -> PyResult<Py<PyAny>> {
    let (out, rec) = detach(py, || {
        let op = operand(body, 0, false, operation)?;
        let rec = if tracked {
            Some(history::recorded(&op, made, operation, || {
                edit(&op.body, &op.order)
            })?)
        } else {
            edit(&op.body, &op.order).kernel(operation)?;
            None
        };
        Ok((Body::from_ops(op.body), rec))
    })?;
    returned(py, Some(out), rec)
}

/// The sheet `body` thickened by `thickness` along its normals (negative: against them), or
/// (`symmetric`) half each way, into a solid. A closed sheet (a single closed shell) thickens
/// into a hollow solid when `closed`. With `history`, which face is the offset of which and
/// which wall was made along which edge.
#[pyfunction]
#[pyo3(signature = (body, thickness, *, symmetric = false, closed = false, history = false))]
fn thicken(
    py: Python<'_>,
    body: PyRef<'_, Body>,
    thickness: f64,
    symmetric: bool,
    closed: bool,
    history: bool,
) -> PyResult<Py<PyAny>> {
    offset_edit(py, &body, history, Made::Offset, "thicken", |b, _| {
        if closed {
            offset::thicken_closed(b, thickness, symmetric)
        } else {
            offset::thicken(b, thickness, symmetric)
        }
    })
}

/// The closed solid `body` grown by `distance` along its outward normals (negative: shrunk),
/// its convex edges rounded with `distance` as the radius (`round`, every point of the result
/// `distance` from the body) or extended until the moved faces meet.
#[pyfunction]
#[pyo3(signature = (body, distance, *, round = true, history = false))]
fn offset_solid(
    py: Python<'_>,
    body: PyRef<'_, Body>,
    distance: f64,
    round: bool,
    history: bool,
) -> PyResult<Py<PyAny>> {
    offset_edit(py, &body, history, Made::Offset, "offset_solid", |b, _| {
        offset::offset_solid(b, distance, round)
    })
}

/// Every face of the sheet `body` moved onto its surface's offset by `distance` along its
/// normal.
#[pyfunction]
#[pyo3(signature = (body, distance, *, history = false))]
fn offset_sheet(
    py: Python<'_>,
    body: PyRef<'_, Body>,
    distance: f64,
    history: bool,
) -> PyResult<Py<PyAny>> {
    offset_edit(py, &body, history, Made::Offset, "offset_sheet", |b, _| {
        offset::offset_sheet(b, distance)
    })
}

/// `body` hollowed: `open_faces` removed and the rest offset into a wall of `thickness`
/// (negative: inward); none opened gives a closed body with an inner void. As `shell`, with the
/// kernel's offset history and the contract (`proved`: the input and result proved valid
/// solids facing out).
#[pyfunction]
#[pyo3(signature = (body, open_faces, thickness, *, proved = true, history = false))]
fn hollow(
    py: Python<'_>,
    body: &Bound<'_, Body>,
    open_faces: Vec<Bound<'_, PyAny>>,
    thickness: f64,
    proved: bool,
    history: bool,
) -> PyResult<Py<PyAny>> {
    let faces = view_indices(body, &open_faces, "hollow")?;
    offset_edit(py, body.get(), history, Made::Offset, "hollow", |b, o| {
        offset::shell_with(b, o, &faces, thickness, contract_of(proved))
    })
}

/// The faces `faces` of the solid `body` moved `distance` along their outward normals, the
/// faces around them extended or trimmed to meet them.
#[pyfunction]
#[pyo3(signature = (body, faces, distance, *, history = false))]
fn offset_faces(
    py: Python<'_>,
    body: &Bound<'_, Body>,
    faces: Vec<Bound<'_, PyAny>>,
    distance: f64,
    history: bool,
) -> PyResult<Py<PyAny>> {
    let picked = view_indices(body, &faces, "offset_faces")?;
    let moved = picked.clone();
    offset_edit(
        py,
        body.get(),
        history,
        Made::Local { moved: &moved },
        "offset_faces",
        |b, o| offset::offset_faces(b, o, &picked, distance),
    )
}

/// The faces `faces` of the solid `body` drafted by `angle` radians about the neutral plane
/// through `neutral_origin` square to `neutral_normal`, leaning in going along `pull`.
#[pyfunction]
#[pyo3(signature = (body, faces, neutral_origin, neutral_normal, pull, angle, *, history = false))]
#[allow(clippy::too_many_arguments)]
fn draft(
    py: Python<'_>,
    body: &Bound<'_, Body>,
    faces: Vec<Bound<'_, PyAny>>,
    neutral_origin: [f64; 3],
    neutral_normal: [f64; 3],
    pull: [f64; 3],
    angle: f64,
    history: bool,
) -> PyResult<Py<PyAny>> {
    let picked = view_indices(body, &faces, "draft")?;
    let moved = picked.clone();
    offset_edit(
        py,
        body.get(),
        history,
        Made::Local { moved: &moved },
        "draft",
        |b, o| offset::draft(b, o, &picked, neutral_origin, neutral_normal, pull, angle),
    )
}

/// A plane tool for `split`, over a box of its parameters that covers `body` wherever the
/// plane lies.
fn plane_tool(body: &ops::Body, plane: ([f64; 3], [f64; 3], [f64; 3])) -> KResult<Tool> {
    let (origin, x, y) = plane;
    let (lo, hi) = body.loose_bounds().kernel("split")?;
    let span = |a: [f64; 3], b: [f64; 3]| {
        a.iter()
            .zip(&b)
            .map(|(p, q)| (p - q) * (p - q))
            .sum::<f64>()
            .sqrt()
    };
    let centre = [0, 1, 2].map(|i| 0.5 * (lo[i] + hi[i]));
    let half = 2.0 * span(lo, hi) + span(centre, origin) + 1.0;
    Ok(Tool {
        surface: Surface::Plane {
            origin,
            u_axis: x,
            v_axis: y,
        },
        domain: [[-half, half], [-half, half]],
    })
}

/// The solid `body` cut in two by the plane through `origin` spanned by the unit `x_dir` and
/// `y_dir`: `(behind, front)`, behind the side its normal `x_dir × y_dir` points away from,
/// each possibly several solids. A plane that misses the body leaves the whole body on both
/// sides (the kernel's answer for an open tool that misses); `None` when a side is empty.
#[pyfunction]
#[pyo3(signature = (body, origin, x_dir, y_dir, *, history = false))]
fn split(
    py: Python<'_>,
    body: PyRef<'_, Body>,
    origin: [f64; 3],
    x_dir: [f64; 3],
    y_dir: [f64; 3],
    history: bool,
) -> PyResult<Py<PyAny>> {
    let body: &Body = &body;
    let made = detach(py, || {
        let op = operand(body, 0, history, "split")?;
        let tool = plane_tool(&op.body, (origin, x_dir, y_dir))?;
        split_result(
            ops_split::split_body(&op.body, &tool).kernel("split")?,
            std::slice::from_ref(&op.topo),
            history,
        )
    })?;
    split_returned(py, made)
}

type Halves = Option<((Body, Option<Recorded>), (Body, Option<Recorded>))>;

fn split_result(
    made: Option<(ops::Body, ops::Body)>,
    operands: &[Arc<Topo>],
    tracked: bool,
) -> KResult<Halves> {
    let Some((a, b)) = made else {
        return Ok(None);
    };
    let read = |x: &ops::Body| -> KResult<Option<Recorded>> {
        if tracked {
            history::read(x, operands, "split").map(Some)
        } else {
            Ok(None)
        }
    };
    let (ha, hb) = (read(&a)?, read(&b)?);
    Ok(Some(((Body::from_ops(a), ha), (Body::from_ops(b), hb))))
}

fn split_returned(py: Python<'_>, made: Halves) -> PyResult<Py<PyAny>> {
    let Some(((a, ha), (b, hb))) = made else {
        return Ok(py.None());
    };
    let (a, b) = (returned(py, Some(a), ha)?, returned(py, Some(b), hb)?);
    Ok((a, b).into_pyobject(py)?.into_any().unbind())
}

/// The solid `body` cut in two by the sheet `sheet` (which must cross it): `(behind, front)`
/// against the normal of the sheet's face `face` (a record index). `None` when the sheet
/// does not divide the body.
#[pyfunction]
#[pyo3(signature = (body, sheet, face = 0, *, history = false))]
fn split_by_sheet(
    py: Python<'_>,
    body: PyRef<'_, Body>,
    sheet: PyRef<'_, Body>,
    face: usize,
    history: bool,
) -> PyResult<Py<PyAny>> {
    let (body, sheet): (&Body, &Body) = (&body, &sheet);
    let made = detach(py, || {
        let op = operand(body, 0, history, "split_by_sheet")?;
        let tool = operand(sheet, 1, history, "split_by_sheet")?;
        let cut = ops_split::split_body_by_sheet(&op.body, &tool.body, &tool.order, face)
            .kernel("split_by_sheet")?;
        split_result(cut, &[op.topo.clone(), tool.topo.clone()], history)
    })?;
    split_returned(py, made)
}

fn record_plane(origin: [f64; 3], x: [f64; 3], y: [f64; 3]) -> solidcore_record::Plane {
    let v = |a: [f64; 3]| solidcore_record::Vec3 {
        x: a[0],
        y: a[1],
        z: a[2],
    };
    solidcore_record::Plane {
        origin: v(origin),
        x: v(x),
        y: v(y),
    }
}

/// The section of the solid `body` by the plane through `origin` spanned by the unit `x_dir`
/// and `y_dir`, as a sheet of planar faces (holes placed); `None` where the plane misses it.
#[pyfunction]
#[pyo3(signature = (body, origin, x_dir, y_dir, *, tolerance = 1e-6))]
fn section(
    py: Python<'_>,
    body: PyRef<'_, Body>,
    origin: [f64; 3],
    x_dir: [f64; 3],
    y_dir: [f64; 3],
    tolerance: f64,
) -> PyResult<Option<Body>> {
    let body: &Body = &body;
    detach(py, || {
        let r = body.resolved()?;
        let plane = record_plane(origin, x_dir, y_dir);
        let regions = prism::plane_section_regions(&r.body, &plane, tolerance).kernel("section")?;
        if regions.is_empty() {
            return Ok(None);
        }
        let mut curves = Vec::new();
        for region in &regions {
            for lp in region.loops() {
                for seg in &lp.segs {
                    curves.push(
                        SweepCurve::from_seg2(seg, &plane).ok_or_else(|| argument("section"))?,
                    );
                }
            }
        }
        ops_sweep::planar_faces(&curves)
            .kernel("section")
            .map(|b| Some(Body::from_ops(b)))
    })
}

/// The curves where the plane through `origin` square to `normal` cuts the faces of `body`
/// (each face's section, the kernel's, within `tolerance`), as free curves; empty where it
/// misses.
#[pyfunction]
#[pyo3(signature = (body, origin, normal, *, tolerance = 1e-6))]
fn section_curves(
    py: Python<'_>,
    body: PyRef<'_, Body>,
    origin: [f64; 3],
    normal: [f64; 3],
    tolerance: f64,
) -> PyResult<Vec<Curve>> {
    let body: &Body = &body;
    detach(py, || {
        let r = body.resolved()?;
        let topo = r.topo()?;
        let mut out = Vec::new();
        for f in 0..topo.record.faces.len() {
            match ops_sweep::face_section(&r.body, &topo.order, f, origin, normal, tolerance) {
                Ok(curves) => out.extend(curves),
                Err(Error::Empty) => {}
                Err(e) => return Err(failure("section_curves", e)),
            }
        }
        out.into_iter()
            .map(|(c, i)| {
                let rec = c.to_record().kernel("section_curves")?;
                Ok(match (&c, rec.nurbs) {
                    // a NURBS is its own record curve, on its own knots
                    (SweepCurve::Nurbs { .. }, _) => Curve::new(rec.curve, i),
                    (_, Some(nurbs)) => Curve::new(nurbs, rec.interval),
                    (_, None) => Curve::new(rec.curve, rec.interval),
                })
            })
            .collect()
    })
}

/// `body` with `tool`'s boundary imprinted on it where they meet (its faces split, no material
/// added or removed): `(body, changed)`. `edges_only` imprints only where `tool`'s edges lie
/// on `body`'s faces.
#[pyfunction]
#[pyo3(signature = (body, tool, *, edges_only = false, history = false))]
fn imprint(
    py: Python<'_>,
    body: PyRef<'_, Body>,
    tool: PyRef<'_, Body>,
    edges_only: bool,
    history: bool,
) -> PyResult<(Py<PyAny>, bool)> {
    let (body, tool): (&Body, &Body) = (&body, &tool);
    let (out, changed, rec) = detach(py, || {
        let a = operand(body, 0, history, "imprint")?;
        let b = operand(tool, 1, history, "imprint")?;
        let sources = [a.topo.clone(), b.topo.clone()];
        let (ab, bb) = (a.body, b.body);
        let (made, changed) = if edges_only {
            ops_boolean::imprint_edges(ab, bb)
        } else {
            ops_boolean::imprint(ab, bb)
        }
        .kernel("imprint")?;
        let rec = if history {
            Some(history::read(&made, &sources, "imprint")?)
        } else {
            None
        };
        Ok((Body::from_ops(made), changed, rec))
    })?;
    Ok((returned(py, Some(out), rec)?, changed))
}

/// A boolean of `body` with `tools`: `"fuse"` (all united), `"cut"` (`body` less every tool,
/// the tools united first) or `"intersect"` (what all share). `proved`: operands and result
/// proved valid solids facing out. `None` when nothing remains; with `history`,
/// `(result, History)`: operand 0 is `body`, operand i the i-th tool.
#[pyfunction]
#[pyo3(signature = (operation, body, tools, *, proved = false, history = false))]
fn boolean(
    py: Python<'_>,
    operation: &str,
    body: PyRef<'_, Body>,
    tools: Vec<PyRef<'_, Body>>,
    proved: bool,
    history: bool,
) -> PyResult<Py<PyAny>> {
    let op = match operation {
        "fuse" | "union" => BooleanOp::Union,
        "cut" | "subtract" => BooleanOp::Subtract,
        "intersect" | "common" => BooleanOp::Intersect,
        _ => {
            return Err(value_error(
                "operation must be 'fuse', 'cut' or 'intersect'",
            ))
        }
    };
    if tools.is_empty() {
        return Err(value_error("boolean: at least one tool"));
    }
    let contract = contract_of(proved);
    let first: &Body = &body;
    let rest: Vec<&Body> = tools.iter().map(|b| &**b).collect();
    let (out, rec) = detach(py, || {
        let mut ops_in = vec![operand(first, 0, history, "boolean")?];
        for (i, t) in rest.iter().enumerate() {
            ops_in.push(operand(t, (i + 1) as u32, history, "boolean")?);
        }
        let sources: Vec<_> = ops_in.iter().map(|o| o.topo.clone()).collect();
        let mut bodies = ops_in.into_iter().map(|o| o.body);
        let Some(target) = bodies.next() else {
            return Err(argument("boolean"));
        };
        let others: Vec<ops::Body> = bodies.collect();
        let made = match op {
            BooleanOp::Union => {
                let mut all = vec![target];
                all.extend(others);
                Some(ops_boolean::union_all_with(all, contract).kernel("boolean")?)
            }
            BooleanOp::Subtract => {
                let tool = if others.len() == 1 {
                    others
                        .into_iter()
                        .next()
                        .ok_or_else(|| argument("boolean"))?
                } else {
                    ops_boolean::union_all_with(others, contract).kernel("boolean")?
                };
                ops_boolean::boolean_with(target, tool, op, contract).kernel("boolean")?
            }
            _ => {
                let mut acc = Some(target);
                for t in others {
                    acc = match acc {
                        Some(a) => {
                            ops_boolean::boolean_with(a, t, op, contract).kernel("boolean")?
                        }
                        None => None,
                    };
                }
                acc
            }
        };
        let rec = match (&made, history) {
            (Some(m), true) => Some(history::read(m, &sources, "boolean")?),
            _ => None,
        };
        Ok((made.map(Body::from_ops), rec))
    })?;
    returned(py, out, rec)
}

/// `body` mirrored in the plane through `origin` square to `normal` (the kernel's reflection;
/// placed lazily, as `Body.moved`).
#[pyfunction]
fn mirror(
    py: Python<'_>,
    body: PyRef<'_, Body>,
    origin: [f64; 3],
    normal: [f64; 3],
) -> PyResult<Body> {
    let m = affine::reflection(origin, normal).map_err(|e| failure("mirror", e).into_py(py))?;
    body.moved(py, place::to_python(&m))
}

/// `body` scaled about `center` by `factor`: one number (uniform) or `(sx, sy, sz)` along the
/// axes (the kernel turns the geometry of a non-uniform scale into NURBS when it is applied).
#[pyfunction]
#[pyo3(signature = (body, factor, center = [0.0, 0.0, 0.0]))]
fn scale(
    py: Python<'_>,
    body: PyRef<'_, Body>,
    factor: Bound<'_, PyAny>,
    center: [f64; 3],
) -> PyResult<Body> {
    if let Ok(f) = factor.extract::<f64>() {
        let m = affine::scaling(center, f).map_err(|e| failure("scale", e).into_py(py))?;
        return body.moved(py, place::to_python(&m));
    }
    let [sx, sy, sz]: [f64; 3] = factor.extract()?;
    let [cx, cy, cz] = center;
    let m = [
        [sx, 0.0, 0.0, cx - sx * cx],
        [0.0, sy, 0.0, cy - sy * cy],
        [0.0, 0.0, sz, cz - sz * cz],
        [0.0, 0.0, 0.0, 1.0],
    ];
    body.moved(py, m)
}

/// `body` with its placement applied now (a non-rigid placement included): the kernel's
/// transform of a copy.
#[pyfunction]
fn transformed(py: Python<'_>, body: PyRef<'_, Body>, matrix: [[f64; 4]; 4]) -> PyResult<Body> {
    let moved = body.moved(py, matrix)?;
    let r = detach(py, || moved.resolved())?;
    Ok(Body::from_resolved(r))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(revolve, m)?)?;
    m.add_function(wrap_pyfunction!(loft, m)?)?;
    m.add_function(wrap_pyfunction!(loft_to_point, m)?)?;
    m.add_function(wrap_pyfunction!(loft_rails, m)?)?;
    m.add_function(wrap_pyfunction!(sweep, m)?)?;
    m.add_function(wrap_pyfunction!(sweep_controlled, m)?)?;
    m.add_function(wrap_pyfunction!(sweep_stations, m)?)?;
    m.add_function(wrap_pyfunction!(screw_sweep, m)?)?;
    m.add_function(wrap_pyfunction!(thicken, m)?)?;
    m.add_function(wrap_pyfunction!(offset_solid, m)?)?;
    m.add_function(wrap_pyfunction!(offset_sheet, m)?)?;
    m.add_function(wrap_pyfunction!(hollow, m)?)?;
    m.add_function(wrap_pyfunction!(offset_faces, m)?)?;
    m.add_function(wrap_pyfunction!(draft, m)?)?;
    m.add_function(wrap_pyfunction!(split, m)?)?;
    m.add_function(wrap_pyfunction!(split_by_sheet, m)?)?;
    m.add_function(wrap_pyfunction!(section, m)?)?;
    m.add_function(wrap_pyfunction!(section_curves, m)?)?;
    m.add_function(wrap_pyfunction!(imprint, m)?)?;
    m.add_function(wrap_pyfunction!(boolean, m)?)?;
    m.add_function(wrap_pyfunction!(mirror, m)?)?;
    m.add_function(wrap_pyfunction!(scale, m)?)?;
    m.add_function(wrap_pyfunction!(transformed, m)?)?;
    Ok(())
}
