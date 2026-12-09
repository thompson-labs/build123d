// Parts of this file are derived from solidfunc (https://github.com/DavidMStraub/solidfunc),
// Copyright (c) 2026 David Straub, MIT License (see licenses/solidfunc-LICENSE).

//! Tessellation through `solidcore-tess`: each face triangulated in its own (u, v), every edge
//! sampled once so neighbouring faces share their boundary points.

use pyo3::prelude::*;
use pyo3::types::PyBytes;
use solidcore_ops::measure::box_max_distance_to_point;
use solidcore_tess::{plan, MeshTolerance};

use crate::body::Body;
use crate::errors::{detach, failure, Kernel};

type Point = [f64; 3];

/// A triangle mesh of a body, grouped by face, with a polyline per edge.
#[pyclass(frozen, module = "solidcore_py", get_all)]
pub struct Mesh {
    /// Vertex positions.
    positions: Vec<Point>,
    /// Unit normals, one per position (outward).
    normals: Vec<Point>,
    /// Triangles as position indices, counter-clockwise seen from outside.
    triangles: Vec<[u32; 3]>,
    /// The body's face index of each triangle.
    triangle_faces: Vec<u32>,
    /// A polyline per edge of the mesh, from its start to its end.
    edges: Vec<Vec<Point>>,
    /// The body's faces each edge polyline bounds.
    edge_faces: Vec<Vec<u32>>,
    /// The chord tolerance the mesh was made to.
    tolerance: f64,
    /// The angular tolerance (radians) the mesh was made to, where one was given.
    angular_tolerance: Option<f64>,
}

#[pymethods]
impl Mesh {
    /// The arrays as raw little-endian buffers, for `numpy.frombuffer`: positions and normals
    /// as float64 (n×3), triangles as uint32 (m×3) and triangle faces as uint32 (m).
    fn buffers<'py>(
        &self,
        py: Python<'py>,
    ) -> (
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
        Bound<'py, PyBytes>,
    ) {
        let f64s = |v: &[Point]| -> Vec<u8> {
            v.iter()
                .flat_map(|p| p.iter().flat_map(|x| x.to_le_bytes()))
                .collect()
        };
        let tris: Vec<u8> = self
            .triangles
            .iter()
            .flat_map(|t| t.iter().flat_map(|i| i.to_le_bytes()))
            .collect();
        let faces: Vec<u8> = self
            .triangle_faces
            .iter()
            .flat_map(|i| i.to_le_bytes())
            .collect();
        (
            PyBytes::new(py, &f64s(&self.positions)),
            PyBytes::new(py, &f64s(&self.normals)),
            PyBytes::new(py, &tris),
            PyBytes::new(py, &faces),
        )
    }

    fn __repr__(&self) -> String {
        format!(
            "<Mesh {} positions, {} triangles, {} edges>",
            self.positions.len(),
            self.triangles.len(),
            self.edges.len()
        )
    }
}

/// A triangle mesh of `body` within `tolerance` (chord height, mm) and, when given,
/// `angular_tolerance` (radians between neighbouring normals). Without a tolerance the kernel's
/// display tolerance for the body's size is used. A face the mesher cannot mesh raises.
#[pyfunction]
#[pyo3(signature = (body, tolerance = None, angular_tolerance = None))]
pub(crate) fn tessellate(
    py: Python<'_>,
    body: PyRef<'_, Body>,
    tolerance: Option<f64>,
    angular_tolerance: Option<f64>,
) -> PyResult<Mesh> {
    let body: &Body = &body;
    detach(py, || {
        let r = body.resolved()?;
        let (lo, hi) = r.body.bounds().kernel("tessellate")?;
        let size = box_max_distance_to_point(lo, hi, lo).kernel("tessellate")?;
        let mut tol = match tolerance {
            Some(chord) => MeshTolerance::display(chord),
            None => MeshTolerance::display_of(size),
        };
        if angular_tolerance.is_some() {
            tol.angle = angular_tolerance;
        }
        let topo = r.topo()?;
        let (plan, stats) = plan(&topo.record, &tol, size).map_err(|e| {
            failure(
                "tessellate",
                solidcore_ops::Error::Mesh(e.to_string().into()),
            )
        })?;
        let (mesh, refused) = plan.evaluate();
        if let Some(face) = stats.unmeshed.first().or_else(|| refused.first()) {
            return Err(failure(
                "tessellate",
                solidcore_ops::Error::Mesh(
                    format!("could not mesh face {}: {}", face.face, face.reason).into(),
                ),
            ));
        }
        let p3 = |p: &solidcore_record::Vec3| [p.x, p.y, p.z];
        Ok(Mesh {
            positions: mesh.positions.iter().map(p3).collect(),
            normals: mesh.normals.iter().map(p3).collect(),
            triangles: mesh.triangles,
            triangle_faces: mesh.tri_face,
            edges: mesh
                .edges
                .iter()
                .map(|e| e.iter().map(p3).collect())
                .collect(),
            edge_faces: mesh.edge_faces,
            tolerance: tol.chord,
            angular_tolerance: tol.angle,
        })
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Mesh>()?;
    m.add_function(wrap_pyfunction!(tessellate, m)?)
}
