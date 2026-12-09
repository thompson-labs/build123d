// Parts of this file are derived from solidfunc (https://github.com/DavidMStraub/solidfunc),
// Copyright (c) 2026 David Straub, MIT License (see licenses/solidfunc-LICENSE).

//! `Body`: an immutable solid or sheet, with a lazy placement.
//!
//! The kernel's operations change the body they are given. A `Body` never exposes one to
//! Python: every operation copies its operands first ([`ops::Body::copy`]), so a Python value
//! never changes under its holder.
//!
//! A `Body` is a shared kernel body (the *base*) and an optional placement. Moving a body only
//! composes the placement, in O(1). The placement is applied (the base copied and transformed by
//! the kernel) the first time an operation needs real coordinates, and the result is cached on
//! the `Body`. Measures that a rigid motion does not change (volume, area) are read from the
//! base without applying it, and a centre of mass is the base's mapped by the placement.

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyTuple, PyType};
use solidcore_ops::check::CheckLevel;
use solidcore_ops::measure::{Adjacency, PointClass};
use solidcore_ops::{self as ops, affine, BooleanOp, Error, Order};
use solidcore_record::brep::{Brep as Record, Shell};

use crate::errors::{argument, detach, failure, record, KResult, Kernel};
use crate::place::{self, Matrix};

/// The relative accuracy measures are integrated to unless the caller asks another.
pub(crate) const ACCURACY: f64 = 1e-6;

/// A body's topology as data: its record (canonical order), the kernel entity of each record
/// index, and who bounds whom.
#[derive(Debug)]
pub(crate) struct Topo {
    pub record: Record,
    pub order: Order,
    pub adjacency: Adjacency,
    /// Per face, whether its shell uses it along its surface's natural normal.
    pub forward: Vec<Option<bool>>,
    /// Per face, the record shell it lies in.
    pub face_shell: Vec<Option<usize>>,
}

/// A kernel body with real coordinates, and its topology once read.
#[derive(Debug)]
pub(crate) struct Resolved {
    pub body: ops::Body,
    topo: OnceLock<Arc<Topo>>,
    /// Faces extracted as sheet bodies, by record index.
    sheets: Mutex<BTreeMap<usize, Arc<Resolved>>>,
}

impl Resolved {
    pub(crate) fn new(body: ops::Body) -> Arc<Resolved> {
        Arc::new(Resolved {
            body,
            topo: OnceLock::new(),
            sheets: Mutex::new(BTreeMap::new()),
        })
    }

    /// The body's record, order and adjacency, read once.
    pub(crate) fn topo(&self) -> KResult<Arc<Topo>> {
        if let Some(t) = self.topo.get() {
            return Ok(Arc::clone(t));
        }
        let (record, order) = self.body.to_record().kernel("topology")?;
        let adjacency = self.body.adjacency(&order).kernel("topology")?;
        let mut forward = vec![None; record.faces.len()];
        let mut face_shell = vec![None; record.faces.len()];
        for (s, shell) in record.shells.iter().enumerate() {
            if let Shell::Faces { faces, .. } = shell {
                for of in faces {
                    if let Some(slot) = forward.get_mut(of.face as usize) {
                        *slot = Some(of.forward);
                    }
                    if let Some(slot) = face_shell.get_mut(of.face as usize) {
                        *slot = Some(s);
                    }
                }
            }
        }
        let topo = Arc::new(Topo {
            record,
            order,
            adjacency,
            forward,
            face_shell,
        });
        let _ = self.topo.set(Arc::clone(&topo));
        Ok(self.topo.get().map_or(topo, Arc::clone))
    }

    /// Face `face` as a sheet body of its own: the body without its other faces
    /// ([`ops::trim::remove_faces`]), made once and shared.
    pub(crate) fn face_sheet(&self, face: usize) -> KResult<Arc<Resolved>> {
        let held = |m: &Mutex<BTreeMap<usize, Arc<Resolved>>>| {
            m.lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get(&face)
                .cloned()
        };
        if let Some(s) = held(&self.sheets) {
            return Ok(s);
        }
        let topo = self.topo()?;
        let count = topo.record.faces.len();
        if face >= count {
            return Err(argument("to_sheet"));
        }
        let sheet = if count == 1 {
            if kind_of(&topo.record) != "sheet" {
                // remove_faces leaves no face to keep, and the record cannot say a closed
                // shell bounds no material
                return Err(crate::errors::gap(
                    "to_sheet",
                    "the only face of a closed body as a sheet of its own",
                ));
            }
            self.copy("to_sheet")?
        } else {
            let others: Vec<usize> = (0..count).filter(|f| *f != face).collect();
            ops::trim::remove_faces(&self.body, &topo.order, &others).kernel("to_sheet")?
        };
        let made = Resolved::new(sheet);
        let mut map = self.sheets.lock().unwrap_or_else(PoisonError::into_inner);
        Ok(Arc::clone(map.entry(face).or_insert(made)))
    }

    /// A copy of the kernel body for an operation to consume.
    pub(crate) fn copy(&self, operation: &str) -> KResult<ops::Body> {
        self.body.copy().kernel(operation)
    }
}

/// An immutable solid or sheet held by the kernel.
///
/// Bodies compare and hash by identity: two `Body` objects are the same only if they are the
/// same Python object. Sub-shapes (faces, edges, vertices) are views that name their body.
#[pyclass(frozen, module = "solidcore_py", weakref)]
pub struct Body {
    base: Arc<Resolved>,
    placement: Option<Matrix>,
    placed: OnceLock<Arc<Resolved>>,
}

impl Body {
    pub(crate) fn from_ops(body: ops::Body) -> Body {
        Body {
            base: Resolved::new(body),
            placement: None,
            placed: OnceLock::new(),
        }
    }

    /// A body on a kernel body that may be shared with others (instances of one part).
    pub(crate) fn from_resolved(base: Arc<Resolved>) -> Body {
        Body::with_placement(base, None)
    }

    fn with_placement(base: Arc<Resolved>, placement: Option<Matrix>) -> Body {
        Body {
            base,
            placement: placement.filter(|m| !place::is_identity(m)),
            placed: OnceLock::new(),
        }
    }

    /// The body with its placement applied, made once.
    pub(crate) fn resolved(&self) -> KResult<Arc<Resolved>> {
        let Some(m) = self.placement else {
            return Ok(Arc::clone(&self.base));
        };
        if let Some(r) = self.placed.get() {
            return Ok(Arc::clone(r));
        }
        let copy = self.base.copy("place")?;
        copy.transform(&m).kernel("place")?;
        let made = Resolved::new(copy);
        let _ = self.placed.set(Arc::clone(&made));
        Ok(self.placed.get().map_or(made, Arc::clone))
    }

    pub(crate) fn topo(&self) -> KResult<Arc<Topo>> {
        self.resolved()?.topo()
    }

    /// The shared kernel body, without the placement.
    pub(crate) fn base(&self) -> &Arc<Resolved> {
        &self.base
    }

    /// The pending placement, in the kernel's convention.
    pub(crate) fn placement_matrix(&self) -> Option<Matrix> {
        self.placement
    }

    /// A body on `base` with `placement` pending (kernel convention).
    pub(crate) fn placed(base: Arc<Resolved>, placement: Option<Matrix>) -> Body {
        Body::with_placement(base, placement)
    }

    /// Whether measures of the base hold for this body as placed (no placement, or a rigid one).
    fn base_measures(&self) -> bool {
        self.placement.as_ref().is_none_or(place::is_rigid)
    }

    fn centre(&self, accuracy: f64) -> KResult<[f64; 3]> {
        if self.base_measures() {
            let c = self
                .base
                .body
                .mass_properties(accuracy)
                .kernel("center_of_mass")?
                .centroid;
            return Ok(match &self.placement {
                Some(m) => place::point(m, c),
                None => c,
            });
        }
        Ok(self
            .resolved()?
            .body
            .mass_properties(accuracy)
            .kernel("center_of_mass")?
            .centroid)
    }
}

/// What a body holds, read off its record.
pub(crate) fn kind_of(record: &Record) -> &'static str {
    let material = record.regions.iter().skip(1).any(|r| !r.void);
    if material {
        "solid"
    } else if !record.faces.is_empty() {
        "sheet"
    } else if !record.edges.is_empty() {
        "wire"
    } else {
        "empty"
    }
}

fn accuracy_ok(accuracy: f64) -> PyResult<f64> {
    if accuracy.is_finite() && accuracy > 0.0 {
        Ok(accuracy)
    } else {
        Err(crate::errors::value_error(
            "accuracy must be finite and positive",
        ))
    }
}

/// The class of a point against a body, as Python reads it.
fn point_class(c: PointClass) -> &'static str {
    match c {
        PointClass::Inside => "inside",
        PointClass::Outside => "outside",
        PointClass::OnBoundary => "on",
    }
}

fn check_level(level: &str) -> PyResult<CheckLevel> {
    match level {
        "basic" => Ok(CheckLevel::Basic),
        "geometry" => Ok(CheckLevel::Geometry),
        "all" => Ok(CheckLevel::All),
        _ => Err(crate::errors::value_error(
            "level must be 'basic', 'geometry' or 'all'",
        )),
    }
}

/// What the kernel's validity check found.
#[pyclass(frozen, module = "solidcore_py", get_all)]
pub struct CheckReport {
    /// Whether no test failed.
    valid: bool,
    /// How many tests failed.
    failures: usize,
    /// The number of each failed test.
    failed_tests: Vec<u32>,
    /// One line per failed test, in the kernel's words.
    text: String,
    /// The level the check ran at.
    level: String,
}

#[pymethods]
impl CheckReport {
    fn __bool__(&self) -> bool {
        self.valid
    }

    fn __repr__(&self) -> String {
        if self.valid {
            format!("<CheckReport valid ({})>", self.level)
        } else {
            format!(
                "<CheckReport {} failed ({}): {:?}>",
                self.failures, self.level, self.failed_tests
            )
        }
    }
}

#[pymethods]
impl Body {
    /// What the body holds: `"solid"`, `"sheet"`, `"wire"` or `"empty"`.
    #[getter]
    fn kind(&self, py: Python<'_>) -> PyResult<&'static str> {
        let topo = detach(py, || self.topo())?;
        Ok(kind_of(&topo.record))
    }

    /// The pending placement as a 4×4 matrix (`p' = M @ p`), or `None` for an unplaced body.
    #[getter]
    fn placement(&self) -> Option<[[f64; 4]; 4]> {
        self.placement.as_ref().map(place::to_python)
    }

    /// Whether the placement has been applied (always true for an unplaced body).
    #[getter]
    fn is_resolved(&self) -> bool {
        self.placement.is_none() || self.placed.get().is_some()
    }

    /// This body moved by `matrix` (`p' = M @ p`, applied after any placement it has). O(1):
    /// the kernel body is shared and the placement applied when first needed.
    pub(crate) fn moved(&self, py: Python<'_>, matrix: [[f64; 4]; 4]) -> PyResult<Body> {
        let m = place::from_python(matrix);
        if affine::inverse(&m).is_err() {
            return Err(argument("moved").into_py(py));
        }
        let placement = match &self.placement {
            Some(old) => affine::then(old, &m).map_err(|e| failure("moved", e).into_py(py))?,
            None => m,
        };
        Ok(Body::with_placement(
            Arc::clone(&self.base),
            Some(placement),
        ))
    }

    /// This body with its placement applied: a body with no pending placement, whose kernel
    /// body is this one's placed copy.
    fn resolve(&self, py: Python<'_>) -> PyResult<Body> {
        let r = detach(py, || self.resolved())?;
        Ok(Body::with_placement(r, None))
    }

    /// Whether `other` shares this body's kernel body (with any placement).
    fn shares_kernel_body(&self, other: PyRef<'_, Body>) -> bool {
        Arc::ptr_eq(&self.base, &other.base)
    }

    /// The body's faces, in record order.
    fn faces<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        crate::topology::body_faces(slf)
    }

    /// The body's edges, in record order.
    fn edges<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        crate::topology::body_edges(slf)
    }

    /// The body's vertices, in record order.
    fn vertices<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        crate::topology::body_vertices(slf)
    }

    /// The body's shells, in record order.
    fn shells<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyTuple>> {
        crate::topology::body_shells(slf)
    }

    /// Face, edge and vertex counts.
    fn counts(&self, py: Python<'_>) -> PyResult<(usize, usize, usize)> {
        let topo = detach(py, || self.topo())?;
        let r = &topo.record;
        Ok((r.faces.len(), r.edges.len(), r.vertices.len()))
    }

    /// How many solids (material lumps) the body has.
    fn solid_count(&self, py: Python<'_>) -> PyResult<usize> {
        detach(py, || self.base.body.solid_count().kernel("solid_count"))
    }

    /// The enclosed volume, integrated to `accuracy` (relative). 0 for a sheet.
    #[pyo3(signature = (accuracy = ACCURACY))]
    fn volume(&self, py: Python<'_>, accuracy: f64) -> PyResult<f64> {
        let accuracy = accuracy_ok(accuracy)?;
        detach(py, || {
            let body = if self.base_measures() {
                Arc::clone(&self.base)
            } else {
                self.resolved()?
            };
            if kind_of(&body.topo()?.record) != "solid" {
                return Ok(0.0);
            }
            body.body.volume(accuracy).kernel("volume")
        })
    }

    /// The area of every face, each counted once, integrated to `accuracy` (relative).
    #[pyo3(signature = (accuracy = ACCURACY))]
    fn area(&self, py: Python<'_>, accuracy: f64) -> PyResult<f64> {
        let accuracy = accuracy_ok(accuracy)?;
        detach(py, || {
            let body = if self.base_measures() {
                Arc::clone(&self.base)
            } else {
                self.resolved()?
            };
            body.body.area(accuracy).kernel("area")
        })
    }

    /// The centre of mass at uniform density (of the area, for a sheet).
    #[pyo3(signature = (accuracy = ACCURACY))]
    fn center_of_mass(&self, py: Python<'_>, accuracy: f64) -> PyResult<(f64, f64, f64)> {
        let accuracy = accuracy_ok(accuracy)?;
        let c = detach(py, || self.centre(accuracy))?;
        Ok((c[0], c[1], c[2]))
    }

    /// Volume, area, centre of mass and the inertia about it, at uniform density 1.
    ///
    /// Returns a dict with `volume`, `area`, `center`, `moments` (Ixx, Iyy, Izz), `products`
    /// (Iyz, Izx, Ixy) and `tensor` (3×3, about the centre, world axes).
    #[pyo3(signature = (accuracy = ACCURACY))]
    fn mass_properties<'py>(
        &self,
        py: Python<'py>,
        accuracy: f64,
    ) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let accuracy = accuracy_ok(accuracy)?;
        let m = detach(py, || {
            self.resolved()?
                .body
                .mass_properties(accuracy)
                .kernel("mass_properties")
        })?;
        let d = pyo3::types::PyDict::new(py);
        d.set_item("volume", m.volume)?;
        d.set_item("area", m.area)?;
        d.set_item("center", m.centroid)?;
        d.set_item("moments", m.moments)?;
        d.set_item("products", m.products)?;
        d.set_item("tensor", m.tensor)?;
        Ok(d)
    }

    /// The axis-aligned bounding box, least corner then greatest. Tight (the extrema of the
    /// exact curves and surfaces) unless `tight` is false, when it is the kernel's quick box
    /// grown by tolerances, which contains the body.
    #[pyo3(signature = (tight = true))]
    fn bounding_box(&self, py: Python<'_>, tight: bool) -> PyResult<([f64; 3], [f64; 3])> {
        detach(py, || {
            let r = self.resolved()?;
            if tight {
                r.body.bounds().kernel("bounding_box")
            } else {
                r.body.loose_bounds().kernel("bounding_box")
            }
        })
    }

    /// The body's tolerance: how near two of its points must be to be one point.
    fn tolerance(&self, py: Python<'_>) -> PyResult<f64> {
        detach(py, || self.resolved()?.body.tolerance().kernel("tolerance"))
    }

    /// Where `point` lies against the body: `"inside"`, `"outside"` or `"on"` (within the
    /// body's tolerance of its boundary).
    fn classify_point(&self, py: Python<'_>, point: [f64; 3]) -> PyResult<&'static str> {
        detach(py, || {
            self.resolved()?
                .body
                .classify_point(point)
                .kernel("classify_point")
                .map(point_class)
        })
    }

    /// The point of the body's boundary (faces, edges, vertices) nearest `point`, and its
    /// distance: `(nearest, distance)`.
    fn closest_point(&self, py: Python<'_>, point: [f64; 3]) -> PyResult<([f64; 3], f64)> {
        detach(py, || {
            let r = self.resolved()?;
            let topo = r.topo()?;
            let faces: Vec<usize> = (0..topo.record.faces.len()).collect();
            let edges: Vec<usize> = (0..topo.record.edges.len()).collect();
            match r
                .body
                .closest_to_point(&topo.order, &faces, &edges, point)
                .kernel("closest_point")?
            {
                Some(c) => Ok((c.to, c.distance)),
                None => Err(failure(
                    "closest_point",
                    Error::Refused {
                        operation: "closest_point",
                        reason: "the kernel found no nearest point",
                    },
                )),
            }
        })
    }

    /// The least distance between the faces of this body and of `other`, with the two
    /// closest points: `(distance, on_self, on_other)`.
    fn distance_to(
        &self,
        py: Python<'_>,
        other: PyRef<'_, Body>,
    ) -> PyResult<(f64, [f64; 3], [f64; 3])> {
        let other: &Body = &other;
        detach(py, || {
            let (a, b) = (self.resolved()?, other.resolved()?);
            let (ta, tb) = (a.topo()?, b.topo()?);
            let fa: Vec<usize> = (0..ta.record.faces.len()).collect();
            let fb: Vec<usize> = (0..tb.record.faces.len()).collect();
            let c = a
                .body
                .closest_faces(&ta.order, &fa, &b.body, &tb.order, &fb)
                .kernel("distance_to")?;
            Ok((c.distance, c.from, c.to))
        })
    }

    /// The kernel's validity check: `level` is `"basic"` (topology), `"geometry"` (adds gaps
    /// against tolerances) or `"all"` (every test).
    #[pyo3(signature = (level = "geometry"))]
    fn check(&self, py: Python<'_>, level: &str) -> PyResult<CheckReport> {
        let lv = check_level(level)?;
        let report = detach(py, || self.resolved()?.body.check(lv).kernel("check"))?;
        Ok(CheckReport {
            valid: report.is_valid(),
            failures: report.failures,
            failed_tests: report.failed_tests(),
            text: report.text,
            level: level.to_owned(),
        })
    }

    /// The body as the bytes of a native `.smb` file (binary unless `ascii`).
    #[pyo3(signature = (ascii = false))]
    fn to_smb<'py>(&self, py: Python<'py>, ascii: bool) -> PyResult<Bound<'py, PyBytes>> {
        let bytes = detach(py, || self.resolved()?.body.to_smb(ascii).kernel("to_smb"))?;
        Ok(PyBytes::new(py, &bytes))
    }

    /// A body from the bytes of a native `.smb` file.
    #[classmethod]
    #[pyo3(signature = (data, ascii = false))]
    fn from_smb(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        data: Vec<u8>,
        ascii: bool,
    ) -> PyResult<Body> {
        detach(py, || ops::Body::from_smb(data, ascii).kernel("from_smb")).map(Body::from_ops)
    }

    /// The body's B-rep record (geometry as data) as JSON.
    fn to_record_json(&self, py: Python<'_>) -> PyResult<String> {
        detach(py, || {
            let topo = self.topo()?;
            serde_json::to_string(&topo.record).map_err(|e| record("to_record_json", e.to_string()))
        })
    }

    /// A body from a B-rep record as JSON. `trusted`: the record keeps the kernel's rules, so
    /// the kernel's healing is skipped.
    #[classmethod]
    #[pyo3(signature = (text, trusted = false))]
    fn from_record_json(
        _cls: &Bound<'_, PyType>,
        py: Python<'_>,
        text: &str,
        trusted: bool,
    ) -> PyResult<Body> {
        detach(py, || {
            let rec: Record = serde_json::from_str(text)
                .map_err(|e| record("from_record_json", e.to_string()))?;
            let (body, _) = ops::Body::from_record(&rec, trusted).kernel("from_record_json")?;
            Ok(Body::from_ops(body))
        })
    }

    /// Pickled as the shared kernel body's `.smb` bytes and the pending placement.
    fn __reduce__<'py>(
        slf: &Bound<'py, Self>,
    ) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyTuple>)> {
        crate::persist::reduce_body(slf)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let topo = detach(py, || self.topo())?;
        let r = &topo.record;
        Ok(format!(
            "<Body {}: {} faces, {} edges, {} vertices{}>",
            kind_of(r),
            r.faces.len(),
            r.edges.len(),
            r.vertices.len(),
            if self.placement.is_some() {
                ", placed"
            } else {
                ""
            }
        ))
    }
}

/// A primitive, placed by `placement` (`p' = M @ p`) when one is given.
fn primitive(
    py: Python<'_>,
    name: &'static str,
    placement: Option<[[f64; 4]; 4]>,
    make: impl FnOnce() -> ops::Result<ops::Body> + Send,
) -> PyResult<Body> {
    let body = detach(py, || make().kernel(name))?;
    let body = Body::from_ops(body);
    match placement {
        Some(m) => body.moved(py, m),
        None => Ok(body),
    }
}

/// A box with one corner at the origin and the opposite one at `(length, width, height)`.
#[pyfunction]
#[pyo3(signature = (length, width, height, *, placement = None))]
fn make_box(
    py: Python<'_>,
    length: f64,
    width: f64,
    height: f64,
    placement: Option<[[f64; 4]; 4]>,
) -> PyResult<Body> {
    primitive(py, "make_box", placement, || {
        ops::make_box([0.0; 3], [length, width, height])
    })
}

/// A cylinder about +Z, its base centred on the origin.
#[pyfunction]
#[pyo3(signature = (radius, height, *, placement = None))]
fn make_cylinder(
    py: Python<'_>,
    radius: f64,
    height: f64,
    placement: Option<[[f64; 4]; 4]>,
) -> PyResult<Body> {
    primitive(py, "make_cylinder", placement, || {
        ops::make_cylinder([0.0; 3], radius, height)
    })
}

/// A cone or frustum about +Z, its base centred on the origin. `top_radius` may be 0 (a
/// point) but not equal to `base_radius`.
#[pyfunction]
#[pyo3(signature = (base_radius, top_radius, height, *, placement = None))]
fn make_cone(
    py: Python<'_>,
    base_radius: f64,
    top_radius: f64,
    height: f64,
    placement: Option<[[f64; 4]; 4]>,
) -> PyResult<Body> {
    primitive(py, "make_cone", placement, || {
        ops::make_cone([0.0; 3], base_radius, top_radius, height)
    })
}

/// A sphere centred on the origin.
#[pyfunction]
#[pyo3(signature = (radius, *, placement = None))]
fn make_sphere(py: Python<'_>, radius: f64, placement: Option<[[f64; 4]; 4]>) -> PyResult<Body> {
    primitive(py, "make_sphere", placement, || {
        ops::make_sphere([0.0; 3], radius)
    })
}

/// A ring torus about +Z centred on the origin, `major_radius > minor_radius > 0`.
#[pyfunction]
#[pyo3(signature = (major_radius, minor_radius, *, placement = None))]
fn make_torus(
    py: Python<'_>,
    major_radius: f64,
    minor_radius: f64,
    placement: Option<[[f64; 4]; 4]>,
) -> PyResult<Body> {
    primitive(py, "make_torus", placement, || {
        ops::make_torus([0.0; 3], major_radius, minor_radius)
    })
}

/// The wedge of the box from the origin to `(dx, dy, dz)` whose face at `y = dy` spans
/// `top_x = (xmin, xmax)` and `top_z = (zmin, zmax)` (a collapsed span makes that face an edge).
#[pyfunction]
#[pyo3(signature = (dx, dy, dz, top_x, top_z, *, placement = None))]
fn make_wedge(
    py: Python<'_>,
    dx: f64,
    dy: f64,
    dz: f64,
    top_x: [f64; 2],
    top_z: [f64; 2],
    placement: Option<[[f64; 4]; 4]>,
) -> PyResult<Body> {
    primitive(py, "make_wedge", placement, || {
        ops::make_wedge([0.0; 3], [dx, dy, dz], top_x, top_z)
    })
}

/// Bodies resolved and copied for an operation to consume.
fn operands(bodies: &[&Body], operation: &str) -> KResult<Vec<ops::Body>> {
    bodies
        .iter()
        .map(|b| b.resolved()?.copy(operation))
        .collect()
}

fn boolean_chain(
    first: &Body,
    others: &[&Body],
    op: BooleanOp,
    name: &'static str,
) -> KResult<Option<Body>> {
    let mut all = Vec::with_capacity(others.len() + 1);
    all.push(first);
    all.extend_from_slice(others);
    let mut copies = operands(&all, name)?.into_iter();
    let Some(mut acc) = copies.next() else {
        return Err(argument(name));
    };
    for tool in copies {
        match ops::boolean::boolean(acc, tool, op).kernel(name)? {
            Some(b) => acc = b,
            None => return Ok(None),
        }
    }
    Ok(Some(Body::from_ops(acc)))
}

/// The union of `body` and `others`. Several at once are united level by level. A union of
/// bodies is never empty; an empty result raises `EmptyResultError`.
#[pyfunction]
#[pyo3(signature = (body, *others))]
fn fuse(py: Python<'_>, body: PyRef<'_, Body>, others: Vec<PyRef<'_, Body>>) -> PyResult<Body> {
    let first: &Body = &body;
    let rest: Vec<&Body> = others.iter().map(|b| &**b).collect();
    detach(py, || {
        if rest.len() <= 1 {
            return boolean_chain(first, &rest, BooleanOp::Union, "fuse")?
                .ok_or_else(|| failure("fuse", Error::Empty));
        }
        let mut all = vec![first];
        all.extend(rest.iter().copied());
        let copies = operands(&all, "fuse")?;
        ops::boolean::union_all(copies)
            .kernel("fuse")
            .map(Body::from_ops)
    })
}

/// `body` less `tools`. `None` when nothing remains. Several tools are united first (the
/// kernel's `union_all`) and taken away at once.
#[pyfunction]
#[pyo3(signature = (body, *tools))]
fn cut(
    py: Python<'_>,
    body: PyRef<'_, Body>,
    tools: Vec<PyRef<'_, Body>>,
) -> PyResult<Option<Body>> {
    let first: &Body = &body;
    let rest: Vec<&Body> = tools.iter().map(|b| &**b).collect();
    detach(py, || {
        if rest.len() <= 1 {
            return boolean_chain(first, &rest, BooleanOp::Subtract, "cut");
        }
        let tool = ops::boolean::union_all(operands(&rest, "cut")?).kernel("cut")?;
        let target = first.resolved()?.copy("cut")?;
        Ok(ops::boolean::boolean(target, tool, BooleanOp::Subtract)
            .kernel("cut")?
            .map(Body::from_ops))
    })
}

/// What `body` and every one of `others` share. `None` when they share no material.
#[pyfunction]
#[pyo3(signature = (body, *others))]
fn intersect(
    py: Python<'_>,
    body: PyRef<'_, Body>,
    others: Vec<PyRef<'_, Body>>,
) -> PyResult<Option<Body>> {
    let first: &Body = &body;
    let rest: Vec<&Body> = others.iter().map(|b| &**b).collect();
    detach(py, || {
        boolean_chain(first, &rest, BooleanOp::Intersect, "intersect")
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Body>()?;
    m.add_class::<CheckReport>()?;
    m.add_function(wrap_pyfunction!(make_box, m)?)?;
    m.add_function(wrap_pyfunction!(make_cylinder, m)?)?;
    m.add_function(wrap_pyfunction!(make_cone, m)?)?;
    m.add_function(wrap_pyfunction!(make_sphere, m)?)?;
    m.add_function(wrap_pyfunction!(make_torus, m)?)?;
    m.add_function(wrap_pyfunction!(make_wedge, m)?)?;
    m.add_function(wrap_pyfunction!(fuse, m)?)?;
    m.add_function(wrap_pyfunction!(cut, m)?)?;
    m.add_function(wrap_pyfunction!(intersect, m)?)?;
    Ok(())
}
