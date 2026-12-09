//! Meshes for files and display, as flat little-endian buffers.
//!
//! Two meshers of `solidcore-tess` are offered. The display plan ([`solidcore_tess::plan`]) is
//! fast and follows a chord tolerance and a facet angle. The mesh path
//! ([`solidcore_tess::mesh`]) is the one for mesh files and analysis: constrained Delaunay on
//! every face, shaped to a smallest angle, slow by design. Either mesh comes per face (each
//! face's vertices its own, with normals and, on request, the face's surface parameters) or
//! welded (one vertex wherever faces meet, so a closed body gives a closed mesh), with a polyline
//! per edge.
//!
//! A body with a rigid placement is meshed from its shared kernel body and the plan moved
//! (`TessPlan::transformed`), so instances of one part are meshed once.

use std::collections::HashMap;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PyBytes;
use solidcore_ops::measure::box_max_distance_to_point;
use solidcore_ops::{affine, Error};
use solidcore_tess::{FacePlan, MeshSpec, MeshTolerance, PoleRule, TessPlan};

use crate::body::{Body, Resolved};
use crate::errors::{detach, failure, value_error, KResult, Kernel};
use crate::place::Matrix;

/// A mesh as flat buffers: positions, normals and parameters as float64, indices as uint32.
#[pyclass(frozen, module = "solidcore_py")]
pub struct MeshBuffers {
    positions: Vec<f64>,
    normals: Option<Vec<f64>>,
    uvs: Option<Vec<f64>>,
    triangles: Vec<u32>,
    triangle_faces: Vec<u32>,
    edge_points: Vec<f64>,
    edge_offsets: Vec<u32>,
    edge_vertices: Option<Vec<u32>>,
    edge_faces: Vec<Vec<u32>>,
    welded: bool,
    tolerance: f64,
    angular_tolerance: Option<f64>,
}

fn f64_bytes<'py>(py: Python<'py>, v: &[f64]) -> Bound<'py, PyBytes> {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    PyBytes::new(py, &bytes)
}

fn u32_bytes<'py>(py: Python<'py>, v: &[u32]) -> Bound<'py, PyBytes> {
    let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
    PyBytes::new(py, &bytes)
}

#[pymethods]
impl MeshBuffers {
    /// Vertex positions, float64, n×3.
    #[getter]
    fn positions<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        f64_bytes(py, &self.positions)
    }

    /// Unit normals, float64, n×3, outward; `None` for a welded mesh (a vertex where faces meet
    /// has no one normal).
    #[getter]
    fn normals<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyBytes>> {
        self.normals.as_deref().map(|v| f64_bytes(py, v))
    }

    /// Each vertex's (u, v) on its face's surface (the parameters the mesher planned the face
    /// in), float64, n×2; `None` unless asked for.
    #[getter]
    fn uvs<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyBytes>> {
        self.uvs.as_deref().map(|v| f64_bytes(py, v))
    }

    /// Triangles as vertex indices, uint32, m×3, counter-clockwise seen from outside.
    #[getter]
    fn triangles<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        u32_bytes(py, &self.triangles)
    }

    /// The body's face index of each triangle, uint32, m.
    #[getter]
    fn triangle_faces<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        u32_bytes(py, &self.triangle_faces)
    }

    /// The points of every edge polyline one after another, float64, k×3.
    #[getter]
    fn edge_points<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        f64_bytes(py, &self.edge_points)
    }

    /// Where each edge's points start in `edge_points`, uint32, e+1 (the last is k): edge `i`
    /// is points `edge_offsets[i]` up to `edge_offsets[i + 1]`, in the body's edge order.
    #[getter]
    fn edge_offsets<'py>(&self, py: Python<'py>) -> Bound<'py, PyBytes> {
        u32_bytes(py, &self.edge_offsets)
    }

    /// For a welded mesh, the vertex index of each edge point, uint32, k; `None` otherwise.
    #[getter]
    fn edge_vertices<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyBytes>> {
        self.edge_vertices.as_deref().map(|v| u32_bytes(py, v))
    }

    /// The body's faces each edge bounds.
    #[getter]
    fn edge_faces(&self) -> Vec<Vec<u32>> {
        self.edge_faces.clone()
    }

    /// Whether the faces share their vertices where they meet.
    #[getter]
    fn welded(&self) -> bool {
        self.welded
    }

    /// The chord tolerance the mesh was made to (mm).
    #[getter]
    fn tolerance(&self) -> f64 {
        self.tolerance
    }

    /// The facet angle the mesh was made to (radians), where one was given.
    #[getter]
    fn angular_tolerance(&self) -> Option<f64> {
        self.angular_tolerance
    }

    /// The number of vertices.
    #[getter]
    fn vertex_count(&self) -> usize {
        self.positions.len() / 3
    }

    /// The number of triangles.
    #[getter]
    fn triangle_count(&self) -> usize {
        self.triangles.len() / 3
    }

    fn __repr__(&self) -> String {
        format!(
            "<MeshBuffers {} vertices, {} triangles, {} edges{}>",
            self.positions.len() / 3,
            self.triangles.len() / 3,
            self.edge_offsets.len().saturating_sub(1),
            if self.welded { ", welded" } else { "" }
        )
    }
}

/// How a mesh is asked for.
#[derive(Clone, Copy)]
struct Ask {
    tolerance: Option<f64>,
    angular_tolerance: Option<f64>,
    exact: bool,
    max_edge_length: Option<f64>,
    min_angle: Option<f64>,
    welded: bool,
    uvs: bool,
}

const OP: &str = "mesh";

fn mesh_failure(why: String) -> crate::errors::Failure {
    failure(OP, Error::Mesh(why.into()))
}

/// A proper rigid motion: what a plan may be moved by.
fn proper_rigid(m: &Matrix) -> bool {
    affine::is_rigid(m, 1e-9, 1e-9) && affine::linear_determinant(m) > 0.0
}

/// The plan of `r`, the tolerance it was made to.
fn plan_of(r: &Resolved, ask: &Ask) -> KResult<(TessPlan, MeshTolerance)> {
    let (lo, hi) = r.body.bounds().kernel(OP)?;
    let size = box_max_distance_to_point(lo, hi, lo).kernel(OP)?;
    let topo = r.topo()?;
    if ask.exact {
        let tol = MeshTolerance::chord(match ask.tolerance {
            Some(t) => t,
            None => MeshTolerance::export_of(size).chord,
        });
        let mut spec = MeshSpec::chord(tol.chord);
        spec.size = ask.max_edge_length;
        if let Some(a) = ask.min_angle {
            spec.min_angle = a;
        }
        let (plan, _) = solidcore_tess::mesh(&topo.record, &spec, size, None)
            .map_err(|e| mesh_failure(e.to_string()))?;
        return Ok((plan, tol));
    }
    let mut tol = match ask.tolerance {
        Some(chord) => MeshTolerance::display(chord),
        None => MeshTolerance::display_of(size),
    };
    if ask.angular_tolerance.is_some() {
        tol.angle = ask.angular_tolerance;
    }
    let (plan, stats) =
        solidcore_tess::plan(&topo.record, &tol, size).map_err(|e| mesh_failure(e.to_string()))?;
    if let Some(face) = stats.unmeshed.first() {
        return Err(mesh_failure(format!(
            "could not mesh face {}: {}",
            face.face, face.reason
        )));
    }
    Ok((plan, tol))
}

/// The (u, v) of each vertex of face `f` as `TessPlan::evaluate` numbers them: its nodes, and
/// where a pole node is replaced by one copy per triangle, the copies after the nodes in the
/// order of the triangles' corners and the node itself left out.
fn face_uvs(f: &FacePlan, out: &mut Vec<f64>) {
    // Poles are applied only on a face with a surface to take their normals from.
    let applied = f.surface.is_some() && !f.poles.is_empty();
    let limit = |k: usize| {
        applied && k < f.fixed.len() && matches!(f.pole(k), Some(PoleRule::Limit { .. }))
    };
    for (k, uv) in f.uv.iter().enumerate() {
        if !limit(k) {
            out.extend_from_slice(uv);
        }
    }
    if applied {
        for k in f.triangles.iter().flatten().map(|&k| k as usize) {
            if limit(k) {
                if let Some(uv) = f.uv.get(k) {
                    out.extend_from_slice(uv);
                }
            }
        }
    }
}

fn buffers(plan: &TessPlan, tol: MeshTolerance, ask: &Ask) -> KResult<MeshBuffers> {
    let flat3 = |v: &[solidcore_record::Vec3]| -> Vec<f64> {
        v.iter().flat_map(|p| [p.x, p.y, p.z]).collect()
    };
    let mut edge_points = Vec::new();
    let mut edge_offsets = vec![0u32];
    let count = |n: usize| {
        u32::try_from(n).map_err(|_| mesh_failure("more points than a uint32 index names".into()))
    };
    if ask.welded {
        let (mesh, refused) = plan.welded().map_err(|e| mesh_failure(e.to_string()))?;
        if let Some(face) = refused.first() {
            return Err(mesh_failure(format!(
                "could not mesh face {}: {}",
                face.face, face.reason
            )));
        }
        let mut edge_vertices = Vec::new();
        for e in &mesh.edges {
            for &v in e {
                if let Some(p) = mesh.positions.get(v as usize) {
                    edge_points.extend([p.x, p.y, p.z]);
                }
                edge_vertices.push(v);
            }
            edge_offsets.push(count(edge_vertices.len())?);
        }
        return Ok(MeshBuffers {
            positions: flat3(&mesh.positions),
            normals: None,
            uvs: None,
            triangles: mesh.triangles.iter().flatten().copied().collect(),
            triangle_faces: mesh.tri_face,
            edge_points,
            edge_offsets,
            edge_vertices: Some(edge_vertices),
            edge_faces: plan.edge_faces.clone(),
            welded: true,
            tolerance: tol.chord,
            angular_tolerance: tol.angle,
        });
    }
    let (mesh, refused) = plan.evaluate();
    if let Some(face) = refused.first() {
        return Err(mesh_failure(format!(
            "could not mesh face {}: {}",
            face.face, face.reason
        )));
    }
    let uvs = if ask.uvs {
        let mut uv = Vec::with_capacity(mesh.positions.len() * 2);
        for f in &plan.faces {
            face_uvs(f, &mut uv);
        }
        if uv.len() != mesh.positions.len() * 2 {
            return Err(mesh_failure(
                "the surface parameters do not match the mesh's vertices".into(),
            ));
        }
        Some(uv)
    } else {
        None
    };
    for e in &mesh.edges {
        edge_points.extend(flat3(e));
        edge_offsets.push(count(edge_points.len() / 3)?);
    }
    Ok(MeshBuffers {
        positions: flat3(&mesh.positions),
        normals: Some(flat3(&mesh.normals)),
        uvs,
        triangles: mesh.triangles.iter().flatten().copied().collect(),
        triangle_faces: mesh.tri_face,
        edge_points,
        edge_offsets,
        edge_vertices: None,
        edge_faces: mesh.edge_faces,
        welded: false,
        tolerance: tol.chord,
        angular_tolerance: tol.angle,
    })
}

/// Mesh each body, each shared kernel body planned once and the plan moved for every rigid
/// placement of it.
fn mesh_all(bodies: &[&Body], ask: &Ask) -> KResult<Vec<MeshBuffers>> {
    let mut plans: HashMap<usize, Arc<(TessPlan, MeshTolerance)>> = HashMap::new();
    let mut out = Vec::with_capacity(bodies.len());
    for body in bodies {
        let m = body.placement_matrix();
        let (base, motion) = match m {
            Some(m) if proper_rigid(&m) => (Arc::clone(body.base()), Some(m)),
            Some(_) => (body.resolved()?, None),
            None => (Arc::clone(body.base()), None),
        };
        let key = Arc::as_ptr(&base) as usize;
        let planned = match plans.get(&key) {
            Some(p) => Arc::clone(p),
            None => {
                let p = Arc::new(plan_of(&base, ask)?);
                plans.insert(key, Arc::clone(&p));
                p
            }
        };
        let (plan, tol) = &*planned;
        out.push(match motion {
            Some(m) => buffers(&plan.transformed(&m), *tol, ask)?,
            None => buffers(plan, *tol, ask)?,
        });
    }
    Ok(out)
}

fn ask(
    tolerance: Option<f64>,
    angular_tolerance: Option<f64>,
    method: &str,
    max_edge_length: Option<f64>,
    min_angle: Option<f64>,
    welded: bool,
    uvs: bool,
) -> PyResult<Ask> {
    let exact = match method {
        "display" => false,
        "mesh" => true,
        _ => return Err(value_error("method is \"display\" or \"mesh\"")),
    };
    if exact && angular_tolerance.is_some() {
        return Err(value_error(
            "the \"mesh\" method follows a chord tolerance and a smallest angle, not an angular tolerance",
        ));
    }
    if !exact && (max_edge_length.is_some() || min_angle.is_some()) {
        return Err(value_error(
            "max_edge_length and min_angle are for the \"mesh\" method",
        ));
    }
    if welded && uvs {
        return Err(value_error(
            "a welded mesh has no surface parameters: a vertex where faces meet has one per face",
        ));
    }
    for t in [tolerance, angular_tolerance, max_edge_length, min_angle]
        .into_iter()
        .flatten()
    {
        if !(t.is_finite() && t > 0.0) {
            return Err(value_error("tolerances and sizes are positive numbers"));
        }
    }
    Ok(Ask {
        tolerance,
        angular_tolerance,
        exact,
        max_edge_length,
        min_angle,
        welded,
        uvs,
    })
}

/// A mesh of `body` as flat buffers.
///
/// `method="display"` (the default) follows `tolerance` (chord height, mm; default a
/// thousandth of the body) and `angular_tolerance` (radians a facet may turn, at least one
/// degree). `method="mesh"` meshes every face by constrained Delaunay to `tolerance` (default
/// 1/5000 of the body), triangle sides at most `max_edge_length` and angles at least
/// `min_angle` (degrees, up to 30): slow, for mesh files and analysis. `welded` gives one vertex
/// wherever faces meet (no normals), so a closed body gives a closed mesh; `uvs` adds each
/// vertex's surface parameters. A face that cannot be meshed raises.
#[pyfunction]
#[pyo3(signature = (
    body, tolerance = None, angular_tolerance = None, *, method = "display",
    max_edge_length = None, min_angle = None, welded = false, uvs = false,
))]
#[allow(clippy::too_many_arguments)]
fn mesh(
    py: Python<'_>,
    body: PyRef<'_, Body>,
    tolerance: Option<f64>,
    angular_tolerance: Option<f64>,
    method: &str,
    max_edge_length: Option<f64>,
    min_angle: Option<f64>,
    welded: bool,
    uvs: bool,
) -> PyResult<MeshBuffers> {
    let a = ask(
        tolerance,
        angular_tolerance,
        method,
        max_edge_length,
        min_angle,
        welded,
        uvs,
    )?;
    let b: &Body = &body;
    let mut out = detach(py, || mesh_all(&[b], &a))?;
    out.pop().ok_or_else(|| value_error("no mesh was made"))
}

/// Meshes of `bodies`, as [`mesh`] makes each: a kernel body several of them share is meshed
/// once and its mesh moved to each rigid placement.
#[pyfunction]
#[pyo3(signature = (
    bodies, tolerance = None, angular_tolerance = None, *, method = "display",
    max_edge_length = None, min_angle = None, welded = false, uvs = false,
))]
#[allow(clippy::too_many_arguments)]
fn mesh_many(
    py: Python<'_>,
    bodies: Vec<PyRef<'_, Body>>,
    tolerance: Option<f64>,
    angular_tolerance: Option<f64>,
    method: &str,
    max_edge_length: Option<f64>,
    min_angle: Option<f64>,
    welded: bool,
    uvs: bool,
) -> PyResult<Vec<MeshBuffers>> {
    let a = ask(
        tolerance,
        angular_tolerance,
        method,
        max_edge_length,
        min_angle,
        welded,
        uvs,
    )?;
    let list: Vec<&Body> = bodies.iter().map(|b| &**b).collect();
    detach(py, || mesh_all(&list, &a))
}

fn f64s(data: &[u8]) -> Option<Vec<f64>> {
    let (chunks, rest) = data.as_chunks::<8>();
    rest.is_empty()
        .then(|| chunks.iter().map(|c| f64::from_le_bytes(*c)).collect())
}

fn u32s(data: &[u8]) -> Option<Vec<u32>> {
    let (chunks, rest) = data.as_chunks::<4>();
    rest.is_empty()
        .then(|| chunks.iter().map(|c| u32::from_le_bytes(*c)).collect())
}

/// A solid from a closed triangle mesh (`positions` float64 n×3, `triangles` uint32 m×3, as
/// little-endian bytes), fitted within `tolerance` (mm): planes and circular cylinders where
/// the kernel certifies them (`"analytic"`), else the mesh's facets with coplanar neighbours
/// joined (`"faceted"`). Returns the body and which of the two it is.
#[pyfunction]
#[pyo3(signature = (positions, triangles, tolerance = 1e-3))]
fn body_from_mesh(
    py: Python<'_>,
    positions: &[u8],
    triangles: &[u8],
    tolerance: f64,
) -> PyResult<(Body, &'static str)> {
    let (Some(p), Some(t)) = (f64s(positions), u32s(triangles)) else {
        return Err(value_error(
            "positions are float64 triples and triangles uint32 triples, as bytes",
        ));
    };
    if !p.len().is_multiple_of(3) || !t.len().is_multiple_of(3) {
        return Err(value_error(
            "positions are float64 triples and triangles uint32 triples, as bytes",
        ));
    }
    let points: Vec<solidcore_record::Vec3> = p
        .as_chunks::<3>()
        .0
        .iter()
        .map(|c| solidcore_record::Vec3::new(c[0], c[1], c[2]))
        .collect();
    let tris: Vec<[u32; 3]> = t.as_chunks::<3>().0.to_vec();
    let (body, kind) = detach(py, || {
        let made = solidcore_ops::mesh_fit::reconstruct_mesh(&points, &tris, tolerance)
            .kernel("body_from_mesh")?;
        let (body, _) =
            solidcore_ops::Body::from_record(&made.body, true).kernel("body_from_mesh")?;
        let kind = match made.kind {
            solidcore_ops::mesh_fit::ReconstructionKind::Analytic => "analytic",
            _ => "faceted",
        };
        Ok((body, kind))
    })?;
    Ok((Body::from_ops(body), kind))
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<MeshBuffers>()?;
    m.add_function(wrap_pyfunction!(mesh, m)?)?;
    m.add_function(wrap_pyfunction!(mesh_many, m)?)?;
    m.add_function(wrap_pyfunction!(body_from_mesh, m)?)
}
