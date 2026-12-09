//! `Curve`: a free curve value, the kernel's record curve over an interval of its parameter.
//!
//! An edge of a body extracted as a curve ([`crate::topology::Edge`]'s `to_curve`) is its curve
//! and interval as the body's record holds them. Every evaluation and measure is the kernel's
//! ([`solidcore_ops::eval_curve`], [`solidcore_ops::curve`]).

use pyo3::prelude::*;
use pyo3::types::PyType;
use solidcore_ops::curve as ops_curve;
use solidcore_ops::eval_curve::ExactCurve;
use solidcore_ops::Error;
use solidcore_record::brep::Curve as Record;

use crate::errors::{detach, failure, record, KResult, Kernel};
use crate::geomtype;
use crate::place;

type Point = (f64, f64, f64);

/// A curve over a parameter interval: a free edge.
#[pyclass(frozen, module = "solidcore_py")]
pub struct Curve {
    curve: Record,
    interval: [f64; 2],
}

impl Curve {
    pub(crate) fn new(curve: Record, interval: [f64; 2]) -> Curve {
        Curve { curve, interval }
    }

    /// The record curve.
    pub(crate) fn record(&self) -> &Record {
        &self.curve
    }

    /// The parameter interval.
    pub(crate) fn bounds(&self) -> [f64; 2] {
        self.interval
    }

    fn exact(&self, operation: &str) -> KResult<ExactCurve> {
        ExactCurve::new(&self.curve).map_err(|e| failure(operation, e))
    }
}

fn no_value(operation: &'static str) -> crate::errors::Failure {
    failure(
        operation,
        Error::Refused {
            operation,
            reason: "the curve gives no value at that parameter",
        },
    )
}

fn v3(v: solidcore_record::Vec3) -> Point {
    (v.x, v.y, v.z)
}

#[pymethods]
impl Curve {
    /// The line segment from `start` to `end`, on `[0, 1]`.
    #[staticmethod]
    fn line(py: Python<'_>, start: [f64; 3], end: [f64; 3]) -> PyResult<Curve> {
        detach(py, || {
            let c = Record::Line { start, end };
            ExactCurve::new(&c).map_err(|e| failure("line", e))?;
            if start == end || !start.iter().chain(&end).all(|x| x.is_finite()) {
                return Err(crate::errors::argument("line"));
            }
            Ok(Curve::new(c, [0.0, 1.0]))
        })
    }

    /// The full circle about `center` of `radius`, in the plane square to `normal`, starting at
    /// `center + radius * x_dir` and running anticlockwise about `normal` (`x_dir` square to
    /// `normal`): the kernel's exact rational quadratic on `[0, 1]`.
    #[staticmethod]
    fn circle(
        py: Python<'_>,
        center: [f64; 3],
        normal: [f64; 3],
        x_dir: [f64; 3],
        radius: f64,
    ) -> PyResult<Curve> {
        detach(py, || {
            ops_curve::circle(center, normal, x_dir, radius)
                .kernel("circle")
                .map(|c| Curve::new(c, [0.0, 1.0]))
        })
    }

    /// The parameter interval `(start, end)`.
    #[getter]
    fn interval(&self) -> (f64, f64) {
        (self.interval[0], self.interval[1])
    }

    /// The point at parameter `t`.
    pub(crate) fn point_at(&self, py: Python<'_>, t: f64) -> PyResult<Point> {
        detach(py, || {
            self.exact("point_at")?
                .point(t)
                .map(v3)
                .ok_or_else(|| no_value("point_at"))
        })
    }

    /// The unit tangent at parameter `t`, along increasing parameter.
    pub(crate) fn tangent_at(&self, py: Python<'_>, t: f64) -> PyResult<Point> {
        detach(py, || {
            self.exact("tangent_at")?
                .jet(t)
                .map(|j| v3(j.tangent))
                .ok_or_else(|| no_value("tangent_at"))
        })
    }

    /// The first derivative at parameter `t`.
    pub(crate) fn derivative_at(&self, py: Python<'_>, t: f64) -> PyResult<Point> {
        detach(py, || {
            self.exact("derivative_at")?
                .derivative(t)
                .map(|d| (d[0], d[1], d[2]))
                .ok_or_else(|| no_value("derivative_at"))
        })
    }

    /// The curvature vector at `t` (towards the centre of curvature, its length the curvature).
    fn curvature_at(&self, py: Python<'_>, t: f64) -> PyResult<Point> {
        detach(py, || {
            self.exact("curvature_at")?
                .jet(t)
                .map(|j| v3(j.curvature))
                .ok_or_else(|| no_value("curvature_at"))
        })
    }

    /// The point at `fraction` of the parameter interval (0 the start, 1 the end).
    fn position_at(&self, py: Python<'_>, fraction: f64) -> PyResult<Point> {
        detach(py, || {
            self.exact("position_at")?
                .at(self.interval, fraction)
                .map(|(p, _)| v3(p))
                .ok_or_else(|| no_value("position_at"))
        })
    }

    /// The start point.
    #[getter]
    fn start_point(&self, py: Python<'_>) -> PyResult<Point> {
        self.point_at(py, self.interval[0])
    }

    /// The end point.
    #[getter]
    fn end_point(&self, py: Python<'_>) -> PyResult<Point> {
        self.point_at(py, self.interval[1])
    }

    /// The exact arc length over the interval.
    fn length(&self, py: Python<'_>) -> PyResult<f64> {
        detach(py, || {
            ops_curve::arc_length(&self.curve, Some(self.interval)).kernel("curve_length")
        })
    }

    /// The point `distance` along the curve from its start (from its end when `from_end`):
    /// `(point, parameter)`.
    #[pyo3(signature = (distance, from_end = false))]
    fn point_at_length(
        &self,
        py: Python<'_>,
        distance: f64,
        from_end: bool,
    ) -> PyResult<(Point, f64)> {
        detach(py, || {
            let s = ops_curve::point_at_arc_length(
                &self.curve,
                Some(self.interval),
                from_end,
                distance,
            )
            .kernel("point_at_length")?;
            Ok(((s.point[0], s.point[1], s.point[2]), s.parameter))
        })
    }

    /// The point of the curve (over its interval) nearest `point`:
    /// `(nearest, parameter, distance)`.
    #[pyo3(signature = (point, tolerance = 1e-9))]
    fn closest_point(
        &self,
        py: Python<'_>,
        point: [f64; 3],
        tolerance: f64,
    ) -> PyResult<(Point, f64, f64)> {
        detach(py, || {
            match ops_curve::closest_point_over(&self.curve, self.interval, point, tolerance)
                .kernel("curve_closest_point")?
            {
                Some(c) => Ok((
                    (c.point[0], c.point[1], c.point[2]),
                    c.parameter,
                    c.distance,
                )),
                None => Err(no_value("curve_closest_point")),
            }
        })
    }

    /// This curve moved by `matrix` (`p' = M @ p`), applied by the kernel.
    fn moved(&self, py: Python<'_>, matrix: [[f64; 4]; 4]) -> PyResult<Curve> {
        let m = place::from_python(matrix);
        detach(py, || {
            let c = ops_curve::transform(&self.curve, &m).kernel("curve_moved")?;
            Ok(Curve::new(c, self.interval))
        })
    }

    /// What the curve is (decision by the kernel, within `tolerance`).
    #[pyo3(signature = (tolerance = 1e-6))]
    fn curve_type(&self, py: Python<'_>, tolerance: f64) -> PyResult<geomtype::CurveType> {
        detach(py, || {
            geomtype::curve_type(&self.curve, self.interval, tolerance)
        })
    }

    /// The record curve and interval as JSON: `{"curve": ..., "interval": [t0, t1]}`.
    fn to_record_json(&self, py: Python<'_>) -> PyResult<String> {
        detach(py, || {
            let c = serde_json::to_value(&self.curve)
                .map_err(|e| record("to_record_json", e.to_string()))?;
            Ok(serde_json::json!({"curve": c, "interval": self.interval}).to_string())
        })
    }

    /// A curve from its record as JSON (as [`Curve::to_record_json`] writes it).
    #[classmethod]
    fn from_record_json(_cls: &Bound<'_, PyType>, py: Python<'_>, text: &str) -> PyResult<Curve> {
        detach(py, || {
            #[derive(serde::Deserialize)]
            struct Held {
                curve: Record,
                interval: [f64; 2],
            }
            let h: Held = serde_json::from_str(text)
                .map_err(|e| record("from_record_json", e.to_string()))?;
            ExactCurve::new(&h.curve).map_err(|e| failure("from_record_json", e))?;
            Ok(Curve::new(h.curve, h.interval))
        })
    }

    fn __repr__(&self) -> String {
        format!(
            "<Curve {} on [{}, {}]>",
            geomtype::curve_storage(&self.curve),
            self.interval[0],
            self.interval[1]
        )
    }
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Curve>()
}
