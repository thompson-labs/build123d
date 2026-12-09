//! Faces from curves: planar faces bounded by closed wires (holes included), 2D booleans of
//! planar sheets, a face on a given surface bounded by curve loops, ruled, boundary (Coons or
//! n-sided) and Gordon surfaces, and the offset of a closed planar profile as faces.
//!
//! Curves are handed to the kernel as profile curves ([`crate::curve_ext::sweep_curve`]): lines
//! and arcs as they are, every other curve as its exact NURBS form over its interval.

use pyo3::prelude::*;
use solidcore_ops::boolean::BooleanOp;
use solidcore_ops::session::run;
use solidcore_ops::Error;
use solidcore_record::brep::Brep as BrepRecord;

use crate::body::Body;
use crate::curve::Curve;
use crate::curve_ext::{bounded, kernel_curve, reversed_record, sweep_curve, Held};
use crate::errors::{argument, detach, failure, KResult, Kernel};
use crate::wire::Wire;

type Point = (f64, f64, f64);

fn held_of(curves: &[PyRef<'_, Curve>]) -> Vec<Held> {
    curves
        .iter()
        .map(|c| (c.record().clone(), c.bounds()))
        .collect()
}

/// A body from a sheet's record (validated by the kernel's conversion).
fn sheet(record: &BrepRecord, operation: &str) -> KResult<Body> {
    let (b, _) = solidcore_ops::Body::from_record(record, false).kernel(operation)?;
    Ok(Body::from_ops(b))
}

/// The planar faces bounded by the closed wire `outer` and the closed wires `holes` inside it,
/// one sheet ([`solidcore_ops::sweep::planar_faces`]). The wires lie in one plane.
#[pyfunction]
#[pyo3(signature = (outer, holes = Vec::new()))]
fn make_face(
    py: Python<'_>,
    outer: PyRef<'_, Wire>,
    holes: Vec<PyRef<'_, Wire>>,
) -> PyResult<Body> {
    let mut loops: Vec<(Vec<Held>, bool)> = vec![(outer.held().to_vec(), outer.closed())];
    loops.extend(holes.iter().map(|w| (w.held().to_vec(), w.closed())));
    detach(py, || {
        if loops.iter().any(|(_, closed)| !closed) {
            return Err(failure(
                "make_face",
                Error::Refused {
                    operation: "make_face",
                    reason: "a face's wires are closed",
                },
            ));
        }
        let curves = loops
            .iter()
            .flat_map(|(l, _)| l.iter())
            .map(|h| sweep_curve(h, "make_face"))
            .collect::<KResult<Vec<_>>>()?;
        solidcore_ops::sweep::planar_faces(&curves)
            .kernel("make_face")
            .map(Body::from_ops)
    })
}

/// The face on the surface of record face `face` of `body`, bounded by the closed wire
/// `outer` and the closed wires `holes`, all lying on that surface: the kernel's trim of the
/// surface by model-space loops (`trim_surface_with_3d_curves`), one sheet. The kernel takes
/// the outer loop anticlockwise about the surface's normal and holes the other way; loops given
/// all the other way round are turned over and tried again.
#[pyfunction]
#[pyo3(signature = (body, face, outer, holes = Vec::new()))]
fn face_on_surface(
    py: Python<'_>,
    body: Py<Body>,
    face: usize,
    outer: PyRef<'_, Wire>,
    holes: Vec<PyRef<'_, Wire>>,
) -> PyResult<Body> {
    const OP: &str = "face_on_surface";
    let mut loops: Vec<Vec<Held>> = vec![outer.held().to_vec()];
    loops.extend(holes.iter().map(|w| w.held().to_vec()));
    detach(py, || {
        let b = body.get();
        let topo = b.topo()?;
        let f = topo.record.faces.get(face).ok_or_else(|| argument(OP))?;
        let label = solidcore_convert::surface(&f.surface).map_err(|_| argument(OP))?;
        let nurbs = match &f.nurbs {
            Some(n) => Some(solidcore_convert::surface(n).map_err(|_| argument(OP))?),
            None => None,
        };
        let domain = f.domain;
        let counts: Vec<usize> = loops.iter().map(Vec::len).collect();
        let records = loops
            .iter()
            .flatten()
            .map(|(c, iv)| {
                solidcore_convert::curve(c)
                    .map(|e| (e, *iv))
                    .map_err(|_| argument(OP))
            })
            .collect::<KResult<Vec<_>>>()?;
        let trim = |records: &[(solidcore::eval::Curve, [f64; 2])]| {
            run(OP, |k| {
                let made = solidcore::surface::face_surface::face_surface(
                    k,
                    &label,
                    nurbs.as_ref(),
                    domain,
                    &[],
                )?;
                let mut curves = Vec::with_capacity(records.len());
                for (ec, iv) in records {
                    curves.push(kernel_curve(k, ec, *iv)?.0);
                }
                solidcore::primitive::api_trim_ops::trim_surface_with_3d_curves(
                    k,
                    made.surface,
                    &counts,
                    curves,
                )
            })
            .kernel(OP)
        };
        // the kernel takes the loops oriented as the surface's normal sees them (the outer
        // anticlockwise); loops given the other way round are tried turned over
        let brep = match trim(&records) {
            Ok(b) => b,
            Err(first) => {
                let mut turned = Vec::with_capacity(loops.len());
                for l in &loops {
                    for h in l.iter().rev() {
                        let (c, iv) = reversed_record(h, OP)?;
                        let e = solidcore_convert::curve(&c).map_err(|_| argument(OP))?;
                        turned.push((e, iv));
                    }
                }
                trim(&turned).map_err(|_| first)?
            }
        };
        Ok(Body::from_ops(solidcore_ops::Body::new(brep)))
    })
}

/// `a` combined with `b`, two sheets of planar faces on one plane: `"fuse"`, `"cut"` (`a`
/// less `b`) or `"intersect"` ([`solidcore_ops::boolean::boolean2d`]); `None` for an empty
/// result.
#[pyfunction]
fn boolean2d(py: Python<'_>, a: Py<Body>, b: Py<Body>, op: &str) -> PyResult<Option<Body>> {
    const OP: &str = "boolean2d";
    let op = match op {
        "fuse" => BooleanOp::Union,
        "cut" => BooleanOp::Subtract,
        "intersect" => BooleanOp::Intersect,
        _ => return Err(argument(OP).into_py(py)),
    };
    detach(py, || {
        let ca = a.get().resolved()?.copy(OP)?;
        let cb = b.get().resolved()?.copy(OP)?;
        Ok(solidcore_ops::boolean::boolean2d(ca, cb, op)
            .kernel(OP)?
            .map(Body::from_ops))
    })
}

/// The ruled surface between curves `a` and `b`, one face; with `reversed`, `b` is taken the
/// other way first ([`solidcore_ops::surface::ruled`]).
#[pyfunction]
#[pyo3(signature = (a, b, reversed = false))]
fn ruled_surface(
    py: Python<'_>,
    a: PyRef<'_, Curve>,
    b: PyRef<'_, Curve>,
    reversed: bool,
) -> PyResult<Body> {
    let (a, b) = (
        (a.record().clone(), a.bounds()),
        (b.record().clone(), b.bounds()),
    );
    detach(py, || {
        let (a, b) = (bounded(&a, "ruled_surface")?, bounded(&b, "ruled_surface")?);
        let r = solidcore_ops::surface::ruled(&a, &b, reversed).kernel("ruled_surface")?;
        sheet(&r, "ruled_surface")
    })
}

/// The surface bounded by `curves` (three or more, end to end round one loop): a Coons patch
/// for three or four, the kernel's n-sided fill for more ([`solidcore_ops::surface::boundary`]).
#[pyfunction]
fn boundary_surface(py: Python<'_>, curves: Vec<PyRef<'_, Curve>>) -> PyResult<Body> {
    let held = held_of(&curves);
    detach(py, || {
        let records = held
            .iter()
            .map(|h| bounded(h, "boundary_surface"))
            .collect::<KResult<Vec<_>>>()?;
        let r = solidcore_ops::surface::boundary(&records).kernel("boundary_surface")?;
        sheet(&r, "boundary_surface")
    })
}

/// The Gordon surface through the curve network `us` by `vs` ([`solidcore_ops::network::gordon`]):
/// `(sheet, bound)`, the bound the kernel's certified distance of the surface from the curves.
#[pyfunction]
fn gordon_surface(
    py: Python<'_>,
    us: Vec<PyRef<'_, Curve>>,
    vs: Vec<PyRef<'_, Curve>>,
) -> PyResult<(Body, f64)> {
    let (us, vs) = (held_of(&us), held_of(&vs));
    detach(py, || {
        let b = |h: &[Held]| {
            h.iter()
                .map(|h| bounded(h, "gordon_surface"))
                .collect::<KResult<Vec<_>>>()
        };
        let (r, bound) =
            solidcore_ops::network::gordon(&b(&us)?, &b(&vs)?).kernel("gordon_surface")?;
        Ok((sheet(&r, "gordon_surface")?, bound))
    })
}

/// The faces of the closed planar profile `loops` offset by `distance` to `side` (`"left"`,
/// `"right"` or `"both"` of each loop's direction, seen down the plane's normal), expanding
/// corners rounded when `round` else extended to meet: the kernel's profile offset
/// (`create_offset_profile`), one sheet.
#[pyfunction]
#[pyo3(signature = (loops, distance, side = "left", round = true))]
fn offset_profile(
    py: Python<'_>,
    loops: Vec<PyRef<'_, Wire>>,
    distance: f64,
    side: &str,
    round: bool,
) -> PyResult<Body> {
    const OP: &str = "offset_profile";
    let kind = match side {
        "left" => 1,
        "right" => 2,
        "both" => 3,
        _ => return Err(argument(OP).into_py(py)),
    };
    let held: Vec<Held> = loops.iter().flat_map(|w| w.held().to_vec()).collect();
    detach(py, || {
        if !(distance.is_finite() && distance > 0.0) {
            return Err(argument(OP));
        }
        let records = held
            .iter()
            .map(|(c, iv)| {
                solidcore_convert::curve(c)
                    .map(|e| (e, *iv))
                    .map_err(|_| argument(OP))
            })
            .collect::<KResult<Vec<_>>>()?;
        let brep = run(OP, |k| {
            let mut curves = Vec::with_capacity(records.len());
            for (ec, iv) in &records {
                curves.push(kernel_curve(k, ec, *iv)?.0);
            }
            let refs: Vec<Option<&solidcore::curve::curve::Curve>> =
                curves.iter().map(Some).collect();
            solidcore::primitive::api_primitives::create_offset_profile(
                k, &refs, distance, kind, round, false,
            )
        })
        .kernel(OP)?;
        Ok(Body::from_ops(solidcore_ops::Body::new(brep)))
    })
}

/// The plane `curves` lie in, `(origin, unit normal)`, certified by the kernel
/// ([`solidcore_ops::curve_plane::plane_of`]); `None` when they are in no one plane or span
/// none.
#[pyfunction]
fn plane_of(py: Python<'_>, curves: Vec<PyRef<'_, Curve>>) -> PyResult<Option<(Point, Point)>> {
    let held = held_of(&curves);
    detach(py, || {
        let records = held
            .iter()
            .map(|h| bounded(h, "plane_of"))
            .collect::<KResult<Vec<_>>>()?;
        Ok(solidcore_ops::curve_plane::plane_of(&records)
            .kernel("plane_of")?
            .map(|p| {
                (
                    (p.origin[0], p.origin[1], p.origin[2]),
                    (p.normal[0], p.normal[1], p.normal[2]),
                )
            }))
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(make_face, m)?)?;
    m.add_function(wrap_pyfunction!(face_on_surface, m)?)?;
    m.add_function(wrap_pyfunction!(boolean2d, m)?)?;
    m.add_function(wrap_pyfunction!(ruled_surface, m)?)?;
    m.add_function(wrap_pyfunction!(boundary_surface, m)?)?;
    m.add_function(wrap_pyfunction!(gordon_surface, m)?)?;
    m.add_function(wrap_pyfunction!(offset_profile, m)?)?;
    m.add_function(wrap_pyfunction!(plane_of, m)?)
}
