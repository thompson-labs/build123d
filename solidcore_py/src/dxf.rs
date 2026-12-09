//! Planar paths as DXF entities: the kernel's conversion of lines, circular arcs, conics and
//! Béziers into lines, circles, arcs in degrees, ellipses, splines and polylines with bulges
//! ([`solidcore_ops::dxf::export`]). The file itself is written by the caller.

use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};
use solidcore_ops::dxf::export::{self, PathShape, PathStyle, ScalarEncoding};
use solidcore_ops::Error;
use solidcore_record::{Seg2, Vec2};

use crate::errors::{detach, failure, value_error};

/// Lengths and numbers as DXF writers store them (64-bit floats, unchanged).
const ENCODING: ScalarEncoding = ScalarEncoding {
    length: |x| x.is_finite().then_some(x),
    dimensionless: |x| x.is_finite().then_some(x),
    // The smallest minor-to-major ratio the DXF ELLIPSE entity takes.
    min_ellipse_ratio: 1e-6,
    turn_snap_radians: 1e-12,
};

fn point(item: &Bound<'_, PyAny>) -> PyResult<Vec2> {
    let (x, y): (f64, f64) = item.extract()?;
    Ok(Vec2::new(x, y))
}

/// A segment as `DrawnPiece.segments` gives it.
fn segment(item: &Bound<'_, PyAny>) -> PyResult<Seg2> {
    let t = item.cast::<PyTuple>()?;
    let kind: String = t.get_item(0)?.extract()?;
    let at = |i: usize| -> PyResult<Vec2> { point(&t.get_item(i)?) };
    Ok(match kind.as_str() {
        "line" => Seg2::Line {
            a: at(1)?,
            b: at(2)?,
        },
        "arc" => Seg2::Arc {
            center: at(1)?,
            radius: t.get_item(2)?.extract()?,
            start: t.get_item(3)?.extract()?,
            sweep: t.get_item(4)?.extract()?,
        },
        "cubic" => Seg2::Cubic {
            p0: at(1)?,
            p1: at(2)?,
            p2: at(3)?,
            p3: at(4)?,
        },
        "conic" => Seg2::Conic {
            a: at(1)?,
            apex: at(2)?,
            b: at(3)?,
            w: t.get_item(4)?.extract()?,
        },
        "bezier" => {
            let pts: Vec<(f64, f64)> = t.get_item(1)?.extract()?;
            let mut p = [Vec2::new(0.0, 0.0); solidcore_record::MAX_BEZIER_CTRL];
            if pts.len() < 2 || pts.len() > p.len() {
                return Err(value_error("a Bézier has 2 to 10 control points"));
            }
            for (slot, (x, y)) in p.iter_mut().zip(&pts) {
                *slot = Vec2::new(*x, *y);
            }
            #[allow(clippy::cast_possible_truncation)]
            Seg2::Bezier {
                n: (pts.len() - 1) as u8,
                p,
            }
        }
        _ => {
            return Err(value_error(
                "a segment is a \"line\", \"arc\", \"cubic\", \"conic\" or \"bezier\" tuple",
            ))
        }
    })
}

fn shape<'py>(py: Python<'py>, s: &PathShape<Vec2>) -> PyResult<Bound<'py, PyTuple>> {
    let p = |v: &Vec2| (v.x, v.y);
    match s {
        PathShape::Line(a, b) => ("line", p(a), p(b)).into_pyobject(py),
        PathShape::Circle { c, r } => ("circle", p(c), *r).into_pyobject(py),
        PathShape::Arc { c, r, a0, a1 } => ("arc", p(c), *r, *a0, *a1).into_pyobject(py),
        PathShape::Ellipse {
            c,
            major,
            ratio,
            t0,
            t1,
        } => ("ellipse", p(c), p(major), *ratio, *t0, *t1).into_pyobject(py),
        PathShape::Spline {
            degree,
            knots,
            ctrl,
            weights,
        } => (
            "spline",
            *degree,
            knots.clone(),
            ctrl.iter().map(p).collect::<Vec<_>>(),
            weights.clone(),
        )
            .into_pyobject(py),
        PathShape::BulgedPolyline { vertices, closed } => (
            "polyline",
            vertices
                .iter()
                .map(|v| (v.at.x, v.at.y, v.bulge))
                .collect::<Vec<_>>(),
            *closed,
        )
            .into_pyobject(py),
    }
}

/// The DXF entities of the planar path `segments` (tuples as `DrawnPiece.segments` gives
/// them), each a tuple: `("line", a, b)`, `("circle", centre, radius)`,
/// `("arc", centre, radius, start degrees, end degrees)` (anticlockwise),
/// `("ellipse", centre, major axis, ratio, start, end)`,
/// `("spline", degree, knots, control points, weights or None)` or
/// `("polyline", [(x, y, bulge), ...], closed)`.
///
/// `style` is `"exact"` (analytic curves and spline controls kept) or `"polyline"` (runs of
/// lines and arcs joined into polylines with bulges, other curves kept between them). A `closed`
/// path that is one whole circle or ellipse comes back as that entity.
#[pyfunction]
#[pyo3(signature = (segments, *, closed = false, style = "exact"))]
fn dxf_entities<'py>(
    py: Python<'py>,
    segments: Vec<Bound<'py, PyAny>>,
    closed: bool,
    style: &str,
) -> PyResult<Bound<'py, PyList>> {
    let segs = segments.iter().map(segment).collect::<PyResult<Vec<_>>>()?;
    let style = match style {
        "exact" => PathStyle::Exact,
        "polyline" => PathStyle::Polyline,
        _ => return Err(value_error("style is \"exact\" or \"polyline\"")),
    };
    let shapes = detach(py, || {
        let refused = |e: export::PathRefusal| {
            let at = e
                .piece
                .map_or(String::new(), |(i, n)| format!(" (piece {i} of {n})"));
            failure("dxf_entities", Error::Record(format!("{}{at}", e.reason)))
        };
        if let Some(whole) =
            export::recognized_path(&segs, closed, style, ENCODING).map_err(refused)?
        {
            return Ok(vec![whole]);
        }
        export::path_shapes(&segs, closed, style, ENCODING).map_err(refused)
    })?;
    let items = shapes
        .iter()
        .map(|s| shape(py, s))
        .collect::<PyResult<Vec<_>>>()?;
    PyList::new(py, items)
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(dxf_entities, m)?)
}
