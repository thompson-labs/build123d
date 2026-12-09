// Parts of this file are derived from solidfunc (https://github.com/DavidMStraub/solidfunc),
// Copyright (c) 2026 David Straub, MIT License (see licenses/solidfunc-LICENSE).

//! Sub-shape views: the faces, edges, vertices and shells of a body as lightweight handles.
//!
//! A view is its body (the Python object) and an index into the body's record (canonical order).
//! Views hash and compare by (body identity, kind, index), so the same face reached twice is
//! one set element, and views passed back to an operation on their body name its entities.
//! Adjacency is read once per body from the kernel ([`solidcore_ops::Body::adjacency`]).

use std::collections::BTreeSet;
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::PyTuple;
use solidcore_ops::blend::{blend_ordered, Blend, BlendOptions, Corners};
use solidcore_ops::eval_curve::ExactCurve;
use solidcore_ops::face_surface::FaceSurface;
use solidcore_ops::Error;
use solidcore_record::brep::{
    Brep as Record, EdgeUseRef, Loop, OrientedFace, Region, Shell as RecordShell,
};

use crate::body::{Body, Topo, ACCURACY};
use crate::curve::Curve;
use crate::errors::{argument, detach, failure, record, KResult, Kernel};
use crate::geomtype;

type Point = (f64, f64, f64);

fn tuple3(p: [f64; 3]) -> Point {
    (p[0], p[1], p[2])
}

fn hash_of(owner: &Py<Body>, kind: u8, index: usize) -> u64 {
    use std::hash::{Hash, Hasher};
    let mut h = std::collections::hash_map::DefaultHasher::new();
    (owner.as_ptr() as usize, kind, index).hash(&mut h);
    h.finish()
}

/// The topology of a view's body.
fn topo_of(py: Python<'_>, owner: &Py<Body>) -> PyResult<Arc<Topo>> {
    let body = owner.get();
    detach(py, || body.topo())
}

/// A face of a body.
#[pyclass(frozen, module = "solidcore_py")]
pub struct Face {
    body: Py<Body>,
    index: usize,
}

/// An edge of a body.
#[pyclass(frozen, module = "solidcore_py")]
pub struct Edge {
    body: Py<Body>,
    index: usize,
}

/// A vertex of a body.
#[pyclass(frozen, module = "solidcore_py")]
pub struct Vertex {
    body: Py<Body>,
    index: usize,
}

/// A shell (a connected set of faces) of a body.
#[pyclass(frozen, module = "solidcore_py")]
pub struct Shell {
    body: Py<Body>,
    index: usize,
}

fn faces_tuple<'py>(
    py: Python<'py>,
    owner: &Py<Body>,
    indices: impl IntoIterator<Item = usize>,
) -> PyResult<Bound<'py, PyTuple>> {
    let items: Vec<Face> = indices
        .into_iter()
        .map(|index| Face {
            body: owner.clone_ref(py),
            index,
        })
        .collect();
    PyTuple::new(py, items)
}

fn edges_tuple<'py>(
    py: Python<'py>,
    owner: &Py<Body>,
    indices: impl IntoIterator<Item = usize>,
) -> PyResult<Bound<'py, PyTuple>> {
    let items: Vec<Edge> = indices
        .into_iter()
        .map(|index| Edge {
            body: owner.clone_ref(py),
            index,
        })
        .collect();
    PyTuple::new(py, items)
}

fn vertices_tuple<'py>(
    py: Python<'py>,
    owner: &Py<Body>,
    indices: impl IntoIterator<Item = usize>,
) -> PyResult<Bound<'py, PyTuple>> {
    let items: Vec<Vertex> = indices
        .into_iter()
        .map(|index| Vertex {
            body: owner.clone_ref(py),
            index,
        })
        .collect();
    PyTuple::new(py, items)
}

/// Distinct items in first-seen order.
fn distinct(items: impl IntoIterator<Item = usize>) -> Vec<usize> {
    let mut seen = BTreeSet::new();
    items.into_iter().filter(|i| seen.insert(*i)).collect()
}

/// A face's distinct edges in loop order.
fn face_edge_list(topo: &Topo, face: usize) -> Vec<usize> {
    distinct(
        topo.adjacency
            .face_edges
            .get(face)
            .into_iter()
            .flatten()
            .copied(),
    )
}

/// A face's distinct vertices: those of its edges, and lone-vertex loops.
fn face_vertex_list(topo: &Topo, face: usize) -> Vec<usize> {
    let mut out = Vec::new();
    for e in face_edge_list(topo, face) {
        if let Some(Some([a, b])) = topo.adjacency.edge_vertices.get(e) {
            out.push(*a);
            out.push(*b);
        }
    }
    if let Some(f) = topo.record.faces.get(face) {
        for l in &f.loops {
            if let Loop::Vertex { vertex } = l {
                out.push(*vertex as usize);
            }
        }
    }
    distinct(out)
}

pub(crate) fn body_faces<'py>(slf: &Bound<'py, Body>) -> PyResult<Bound<'py, PyTuple>> {
    let py = slf.py();
    let topo = detach(py, || slf.get().topo())?;
    faces_tuple(py, &slf.clone().unbind(), 0..topo.record.faces.len())
}

pub(crate) fn body_edges<'py>(slf: &Bound<'py, Body>) -> PyResult<Bound<'py, PyTuple>> {
    let py = slf.py();
    let topo = detach(py, || slf.get().topo())?;
    edges_tuple(py, &slf.clone().unbind(), 0..topo.record.edges.len())
}

pub(crate) fn body_vertices<'py>(slf: &Bound<'py, Body>) -> PyResult<Bound<'py, PyTuple>> {
    let py = slf.py();
    let topo = detach(py, || slf.get().topo())?;
    vertices_tuple(py, &slf.clone().unbind(), 0..topo.record.vertices.len())
}

pub(crate) fn body_shells<'py>(slf: &Bound<'py, Body>) -> PyResult<Bound<'py, PyTuple>> {
    let py = slf.py();
    let topo = detach(py, || slf.get().topo())?;
    let owner = slf.clone().unbind();
    let items: Vec<Shell> = (0..topo.record.shells.len())
        .map(|index| Shell {
            body: owner.clone_ref(py),
            index,
        })
        .collect();
    PyTuple::new(py, items)
}

/// One face of `record` as a sheet record of its own: the face, its edges and vertices
/// renumbered, in an open shell that uses it as `forward` says.
fn face_record(rec: &Record, face: usize, forward: bool) -> Option<Record> {
    let f = rec.faces.get(face)?;
    let mut edges: Vec<usize> = Vec::new();
    let mut vertices: Vec<usize> = Vec::new();
    let mut new_face = f.clone();
    let mut edge_uses: Vec<Vec<EdgeUseRef>> = Vec::new();
    for (li, l) in new_face.loops.iter_mut().enumerate() {
        match l {
            Loop::Edges { edges: uses } => {
                for (pi, u) in uses.iter_mut().enumerate() {
                    let old = u.edge as usize;
                    let at = match edges.iter().position(|e| *e == old) {
                        Some(i) => i,
                        None => {
                            edges.push(old);
                            edge_uses.push(Vec::new());
                            edges.len() - 1
                        }
                    };
                    u.edge = u32::try_from(at).ok()?;
                    edge_uses.get_mut(at)?.push(EdgeUseRef {
                        face: 0,
                        r#loop: u32::try_from(li).ok()?,
                        position: u32::try_from(pi).ok()?,
                        upper: !u.forward,
                    });
                }
            }
            Loop::Vertex { vertex } => {
                let old = *vertex as usize;
                let at = match vertices.iter().position(|v| *v == old) {
                    Some(i) => i,
                    None => {
                        vertices.push(old);
                        vertices.len() - 1
                    }
                };
                *vertex = u32::try_from(at).ok()?;
            }
        }
    }
    let mut new_edges = Vec::with_capacity(edges.len());
    for (i, &old) in edges.iter().enumerate() {
        let mut e = rec.edges.get(old)?.clone();
        for v in &mut e.vertices {
            let o = *v as usize;
            let at = match vertices.iter().position(|x| *x == o) {
                Some(i) => i,
                None => {
                    vertices.push(o);
                    vertices.len() - 1
                }
            };
            *v = u32::try_from(at).ok()?;
        }
        e.uses = edge_uses.get(i)?.clone();
        new_edges.push(e);
    }
    let new_vertices = vertices
        .iter()
        .map(|&v| rec.vertices.get(v).cloned())
        .collect::<Option<Vec<_>>>()?;
    Some(Record {
        version: rec.version,
        tolerance: rec.tolerance,
        regions: vec![Region {
            shells: vec![0],
            void: false,
        }],
        shells: vec![RecordShell::Faces {
            faces: vec![OrientedFace { face: 0, forward }],
            wires: Vec::new(),
        }],
        faces: vec![new_face],
        edges: new_edges,
        vertices: new_vertices,
    })
}

#[pymethods]
impl Face {
    /// The body this face belongs to.
    #[getter]
    fn body(&self, py: Python<'_>) -> Py<Body> {
        self.body.clone_ref(py)
    }

    /// The face's index in its body's record.
    #[getter]
    fn index(&self) -> usize {
        self.index
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .cast::<Face>()
            .is_ok_and(|o| o.get().body.is(&self.body) && o.get().index == self.index)
    }

    fn __hash__(&self) -> u64 {
        hash_of(&self.body, 0, self.index)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let topo = topo_of(py, &self.body)?;
        let kind = topo
            .record
            .faces
            .get(self.index)
            .map_or("?", |f| geomtype::surface_storage(&f.surface));
        Ok(format!("<Face {} ({kind})>", self.index))
    }

    /// The face's distinct edges, loop by loop (outer loop first).
    fn edges<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let topo = topo_of(py, &self.body)?;
        edges_tuple(py, &self.body, face_edge_list(&topo, self.index))
    }

    /// The face's loops, outer first, each as its edges in the order the loop runs (a lone
    /// vertex loop is empty).
    fn loops<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let topo = topo_of(py, &self.body)?;
        let f = topo
            .record
            .faces
            .get(self.index)
            .ok_or_else(|| argument("loops").into_py(py))?;
        let loops: Vec<Bound<'py, PyTuple>> = f
            .loops
            .iter()
            .map(|l| match l {
                Loop::Edges { edges } => {
                    edges_tuple(py, &self.body, edges.iter().map(|u| u.edge as usize))
                }
                Loop::Vertex { .. } => Ok(PyTuple::empty(py)),
            })
            .collect::<PyResult<_>>()?;
        PyTuple::new(py, loops)
    }

    /// The face's distinct vertices.
    fn vertices<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let topo = topo_of(py, &self.body)?;
        vertices_tuple(py, &self.body, face_vertex_list(&topo, self.index))
    }

    /// The faces sharing an edge with this one.
    fn adjacent_faces<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let topo = topo_of(py, &self.body)?;
        let mut out = Vec::new();
        for e in face_edge_list(&topo, self.index) {
            if let Some(fs) = topo.adjacency.edge_faces.get(e) {
                out.extend(fs.iter().copied().filter(|f| *f != self.index));
            }
        }
        faces_tuple(py, &self.body, distinct(out))
    }

    /// The shell the face lies in.
    fn shell(&self, py: Python<'_>) -> PyResult<Option<Shell>> {
        let topo = topo_of(py, &self.body)?;
        Ok(topo
            .face_shell
            .get(self.index)
            .copied()
            .flatten()
            .map(|index| Shell {
                body: self.body.clone_ref(py),
                index,
            }))
    }

    /// Whether the face's outward normal is its surface's natural normal (∂S/∂u × ∂S/∂v).
    #[getter]
    fn is_forward(&self, py: Python<'_>) -> PyResult<bool> {
        let topo = topo_of(py, &self.body)?;
        Ok(topo.forward.get(self.index).copied().flatten().unwrap_or(true))
    }

    /// The face's area, integrated to `accuracy` (relative).
    #[pyo3(signature = (accuracy = ACCURACY))]
    fn area(&self, py: Python<'_>, accuracy: f64) -> PyResult<f64> {
        let body = self.body.get();
        let index = self.index;
        detach(py, || {
            let r = body.resolved()?;
            let topo = r.topo()?;
            r.body
                .face_area(&topo.order, index, accuracy)
                .kernel("face_area")
        })
    }

    /// The centroid of the face's area.
    #[pyo3(signature = (accuracy = ACCURACY))]
    fn center(&self, py: Python<'_>, accuracy: f64) -> PyResult<Point> {
        let body = self.body.get();
        let index = self.index;
        detach(py, || {
            let r = body.resolved()?;
            let topo = r.topo()?;
            r.body
                .face_centroid(&topo.order, index, accuracy)
                .kernel("face_center")
                .map(|c| tuple3(c.centroid))
        })
    }

    /// The face's parameter box, `((u0, u1), (v0, v1))`.
    fn uv_bounds(&self, py: Python<'_>) -> PyResult<([f64; 2], [f64; 2])> {
        let topo = topo_of(py, &self.body)?;
        let f = topo
            .record
            .faces
            .get(self.index)
            .ok_or_else(|| argument("uv_bounds").into_py(py))?;
        Ok((f.domain[0], f.domain[1]))
    }

    /// The point of the face's surface at `(u, v)`.
    fn point_at(&self, py: Python<'_>, u: f64, v: f64) -> PyResult<Point> {
        let body = self.body.get();
        let index = self.index;
        detach(py, || {
            let topo = body.topo()?;
            let s = FaceSurface::of(&topo.record, index).kernel("point_at")?;
            s.point([u, v]).kernel("point_at").map(tuple3)
        })
    }

    /// The outward unit normal at `(u, v)`: the surface's natural normal, reversed where the
    /// face is used against it ([`Face::is_forward`]).
    fn normal_at(&self, py: Python<'_>, u: f64, v: f64) -> PyResult<Point> {
        let body = self.body.get();
        let index = self.index;
        detach(py, || {
            let topo = body.topo()?;
            let s = FaceSurface::of(&topo.record, index).kernel("normal_at")?;
            let n = s.normal([u, v]).kernel("normal_at")?;
            let forward = topo.forward.get(index).copied().flatten().unwrap_or(true);
            Ok(if forward {
                tuple3(n)
            } else {
                (-n[0], -n[1], -n[2])
            })
        })
    }

    /// The outward unit normal at `point` on the face, or `None` when the point is not on it.
    fn normal_at_point(&self, py: Python<'_>, point: [f64; 3]) -> PyResult<Option<Point>> {
        let body = self.body.get();
        let index = self.index;
        detach(py, || {
            let r = body.resolved()?;
            let topo = r.topo()?;
            r.body
                .face_normal_at_point(&topo.order, index, point)
                .kernel("normal_at_point")
                .map(|n| n.map(|n| tuple3(n.value)))
        })
    }

    /// The point of the face's surface nearest `point`, searched within the face's parameter
    /// box (not clipped to its trim loops): `(nearest, (u, v), distance)`.
    fn closest_point(
        &self,
        py: Python<'_>,
        point: [f64; 3],
    ) -> PyResult<(Point, (f64, f64), f64)> {
        let body = self.body.get();
        let index = self.index;
        detach(py, || {
            let topo = body.topo()?;
            let s = FaceSurface::of(&topo.record, index).kernel("closest_point")?;
            let c = s.closest_point_from_middle(point).kernel("closest_point")?;
            Ok((tuple3(c.point), (c.uv[0], c.uv[1]), c.distance))
        })
    }

    /// The point on the trimmed face nearest `point` when `point` lies on the face within
    /// `tolerance`, else `None`.
    #[pyo3(signature = (point, tolerance = 1e-6))]
    fn project_point(
        &self,
        py: Python<'_>,
        point: [f64; 3],
        tolerance: f64,
    ) -> PyResult<Option<Point>> {
        let body = self.body.get();
        let index = self.index;
        detach(py, || {
            let r = body.resolved()?;
            let topo = r.topo()?;
            r.body
                .point_on_face(&topo.order, index, point, tolerance)
                .kernel("project_point")
                .map(|p| p.map(tuple3))
        })
    }

    /// What the face's surface is (decision by the kernel, within `tolerance`).
    #[pyo3(signature = (tolerance = 1e-6))]
    fn surface_type(&self, py: Python<'_>, tolerance: f64) -> PyResult<geomtype::SurfaceType> {
        let body = self.body.get();
        let index = self.index;
        detach(py, || {
            let topo = body.topo()?;
            geomtype::face_type(&topo, index, tolerance)
        })
    }

    /// This face as a sheet body of its own (the face, its edges and vertices, copied out).
    fn to_sheet(&self, py: Python<'_>) -> PyResult<Body> {
        let body = self.body.get();
        let index = self.index;
        detach(py, || {
            let topo = body.topo()?;
            let forward = topo.forward.get(index).copied().flatten().unwrap_or(true);
            let rec = face_record(&topo.record, index, forward)
                .ok_or_else(|| record("to_sheet", "face not in its record".into()))?;
            let (made, _) = solidcore_ops::Body::from_record(&rec, true).kernel("to_sheet")?;
            Ok(Body::from_ops(made))
        })
    }

    /// The face's axis-aligned bounding box (of the face extracted as a sheet).
    fn bounding_box(&self, py: Python<'_>) -> PyResult<([f64; 3], [f64; 3])> {
        let sheet = self.to_sheet(py)?;
        detach(py, || sheet.resolved()?.body.bounds().kernel("face_bounding_box"))
    }
}

#[pymethods]
impl Edge {
    /// The body this edge belongs to.
    #[getter]
    fn body(&self, py: Python<'_>) -> Py<Body> {
        self.body.clone_ref(py)
    }

    /// The edge's index in its body's record.
    #[getter]
    fn index(&self) -> usize {
        self.index
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .cast::<Edge>()
            .is_ok_and(|o| o.get().body.is(&self.body) && o.get().index == self.index)
    }

    fn __hash__(&self) -> u64 {
        hash_of(&self.body, 1, self.index)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let topo = topo_of(py, &self.body)?;
        let kind = topo
            .record
            .edges
            .get(self.index)
            .map_or("?", |e| geomtype::curve_storage(&e.curve));
        Ok(format!("<Edge {} ({kind})>", self.index))
    }

    /// The faces the edge bounds.
    fn faces<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let topo = topo_of(py, &self.body)?;
        let fs = topo
            .adjacency
            .edge_faces
            .get(self.index)
            .cloned()
            .unwrap_or_default();
        faces_tuple(py, &self.body, distinct(fs))
    }

    /// The edge's start and end vertices (one vertex twice for a closed edge); empty for an
    /// edge without both.
    fn vertices<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let topo = topo_of(py, &self.body)?;
        let ends = topo
            .adjacency
            .edge_vertices
            .get(self.index)
            .copied()
            .flatten();
        vertices_tuple(py, &self.body, ends.into_iter().flatten())
    }

    /// Whether the edge starts and ends at one vertex.
    #[getter]
    fn is_closed(&self, py: Python<'_>) -> PyResult<bool> {
        let topo = topo_of(py, &self.body)?;
        Ok(matches!(
            topo.adjacency.edge_vertices.get(self.index),
            Some(Some([a, b])) if a == b
        ))
    }

    /// The edge's parameter interval, from its start vertex to its end vertex.
    #[getter]
    fn interval(&self, py: Python<'_>) -> PyResult<(f64, f64)> {
        let topo = topo_of(py, &self.body)?;
        let e = topo
            .record
            .edges
            .get(self.index)
            .ok_or_else(|| argument("interval").into_py(py))?;
        Ok((e.interval[0], e.interval[1]))
    }

    /// The edge's length, integrated to `accuracy` (relative).
    #[pyo3(signature = (accuracy = 1e-9))]
    fn length(&self, py: Python<'_>, accuracy: f64) -> PyResult<f64> {
        let body = self.body.get();
        let index = self.index;
        detach(py, || {
            let r = body.resolved()?;
            let topo = r.topo()?;
            r.body
                .edge_length(&topo.order, index, accuracy)
                .kernel("edge_length")
        })
    }

    /// The point at parameter `t` (in [`Edge::interval`]).
    fn point_at(&self, py: Python<'_>, t: f64) -> PyResult<Point> {
        self.curve(py)?.point_at(py, t)
    }

    /// The unit tangent at parameter `t`, along increasing parameter.
    fn tangent_at(&self, py: Python<'_>, t: f64) -> PyResult<Point> {
        self.curve(py)?.tangent_at(py, t)
    }

    /// The first derivative at parameter `t`.
    fn derivative_at(&self, py: Python<'_>, t: f64) -> PyResult<Point> {
        self.curve(py)?.derivative_at(py, t)
    }

    /// The point of the edge nearest `point`: `(nearest, parameter, distance)`.
    fn closest_point(&self, py: Python<'_>, point: [f64; 3]) -> PyResult<(Point, f64, f64)> {
        let body = self.body.get();
        let index = self.index;
        detach(py, || {
            let r = body.resolved()?;
            let topo = r.topo()?;
            match r
                .body
                .edge_closest_point(&topo.order, index, point)
                .kernel("edge_closest_point")?
            {
                Some(c) => Ok((tuple3(c.point), c.parameter, c.distance)),
                None => Err(failure(
                    "edge_closest_point",
                    Error::Refused {
                        operation: "edge_closest_point",
                        reason: "the kernel found no nearest point",
                    },
                )),
            }
        })
    }

    /// What the edge's curve is (decision by the kernel, within `tolerance`).
    #[pyo3(signature = (tolerance = 1e-6))]
    fn curve_type(&self, py: Python<'_>, tolerance: f64) -> PyResult<geomtype::CurveType> {
        let body = self.body.get();
        let index = self.index;
        detach(py, || {
            let topo = body.topo()?;
            geomtype::edge_type(&topo, index, tolerance)
        })
    }

    /// The edge's curve over its interval, as a free curve value.
    fn to_curve(&self, py: Python<'_>) -> PyResult<Curve> {
        self.curve(py)
    }
}

impl Edge {
    fn curve(&self, py: Python<'_>) -> PyResult<Curve> {
        let topo = topo_of(py, &self.body)?;
        let e = topo
            .record
            .edges
            .get(self.index)
            .ok_or_else(|| argument("edge").into_py(py))?;
        let curve = e.parameters().clone();
        // checked once here so evaluation errors later are the kernel's
        ExactCurve::new(&curve).map_err(|err| failure("edge_curve", err).into_py(py))?;
        Ok(Curve::new(curve, e.interval))
    }
}

#[pymethods]
impl Vertex {
    /// The body this vertex belongs to.
    #[getter]
    fn body(&self, py: Python<'_>) -> Py<Body> {
        self.body.clone_ref(py)
    }

    /// The vertex's index in its body's record.
    #[getter]
    fn index(&self) -> usize {
        self.index
    }

    /// The vertex's point.
    #[getter]
    fn point(&self, py: Python<'_>) -> PyResult<Point> {
        let topo = topo_of(py, &self.body)?;
        topo.adjacency
            .vertex_points
            .get(self.index)
            .map(|p| tuple3(*p))
            .ok_or_else(|| argument("vertex").into_py(py))
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .cast::<Vertex>()
            .is_ok_and(|o| o.get().body.is(&self.body) && o.get().index == self.index)
    }

    fn __hash__(&self) -> u64 {
        hash_of(&self.body, 2, self.index)
    }

    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        let (x, y, z) = self.point(py)?;
        Ok(format!("<Vertex {} ({x}, {y}, {z})>", self.index))
    }

    /// The edges that start or end here.
    fn edges<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let topo = topo_of(py, &self.body)?;
        let es = topo
            .adjacency
            .edge_vertices
            .iter()
            .enumerate()
            .filter(|(_, v)| v.is_some_and(|[a, b]| a == self.index || b == self.index))
            .map(|(i, _)| i);
        edges_tuple(py, &self.body, es.collect::<Vec<_>>())
    }

    /// The faces that touch this vertex.
    fn faces<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let topo = topo_of(py, &self.body)?;
        let fs: Vec<usize> = (0..topo.record.faces.len())
            .filter(|&f| face_vertex_list(&topo, f).contains(&self.index))
            .collect();
        faces_tuple(py, &self.body, fs)
    }
}

#[pymethods]
impl Shell {
    /// The body this shell belongs to.
    #[getter]
    fn body(&self, py: Python<'_>) -> Py<Body> {
        self.body.clone_ref(py)
    }

    /// The shell's index in its body's record.
    #[getter]
    fn index(&self) -> usize {
        self.index
    }

    fn __eq__(&self, other: &Bound<'_, PyAny>) -> bool {
        other
            .cast::<Shell>()
            .is_ok_and(|o| o.get().body.is(&self.body) && o.get().index == self.index)
    }

    fn __hash__(&self) -> u64 {
        hash_of(&self.body, 3, self.index)
    }

    fn __repr__(&self) -> String {
        format!("<Shell {}>", self.index)
    }

    /// The shell's faces.
    fn faces<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyTuple>> {
        let topo = topo_of(py, &self.body)?;
        let fs = match topo.record.shells.get(self.index) {
            Some(RecordShell::Faces { faces, .. }) => {
                faces.iter().map(|f| f.face as usize).collect()
            }
            _ => Vec::new(),
        };
        faces_tuple(py, &self.body, fs)
    }

    /// Whether the shell is closed: it separates two regions of space.
    #[getter]
    fn is_closed(&self, py: Python<'_>) -> PyResult<bool> {
        let topo = topo_of(py, &self.body)?;
        let listed = topo
            .record
            .regions
            .iter()
            .filter(|r| r.shells.contains(&(self.index as u32)))
            .count();
        Ok(listed >= 2)
    }
}

/// Record indices of `views`, checking that each belongs to `body`; repeated ones once.
fn own_indices<'py, T: PyClass + Sync>(
    py: Python<'py>,
    body: &Bound<'py, Body>,
    views: &[PyRef<'py, T>],
    owner: impl Fn(&T) -> (&Py<Body>, usize),
    operation: &str,
) -> PyResult<Vec<usize>> {
    let mut out = Vec::new();
    for v in views {
        let (b, i) = owner(v);
        if !b.bind(py).is(body) {
            return Err(crate::errors::value_error(format!(
                "{operation}: every sub-shape must belong to the body it is applied to"
            )));
        }
        out.push(i);
    }
    Ok(distinct(out))
}

fn blend_edges(
    py: Python<'_>,
    body: &Bound<'_, Body>,
    edges: Vec<PyRef<'_, Edge>>,
    size: f64,
    kind: Blend,
    operation: &'static str,
) -> PyResult<Body> {
    let indices = own_indices(py, body, &edges, |e| (&e.body, e.index), operation)?;
    if indices.is_empty() {
        return Err(argument(operation).into_py(py));
    }
    let body = body.get();
    detach(py, || {
        let r = body.resolved()?;
        let topo = r.topo()?;
        let (copy, order) = r.body.copy_with_order(&topo.order).kernel(operation)?;
        blend_ordered(
            &copy,
            &order,
            kind,
            &indices,
            &[size],
            &[],
            Corners::Filled,
            BlendOptions::default(),
        )
        .kernel(operation)?;
        Ok(Body::from_ops(copy))
    })
}

/// `body` with `edges` rounded at `radius`. A radius too large raises `KernelRefusalError`
/// with the largest that fits in `fit` where the kernel finds it.
#[pyfunction]
fn fillet(
    py: Python<'_>,
    body: &Bound<'_, Body>,
    edges: Vec<PyRef<'_, Edge>>,
    radius: f64,
) -> PyResult<Body> {
    blend_edges(py, body, edges, radius, Blend::Round, "fillet")
}

/// `body` with `edges` chamfered at `distance` along both faces.
#[pyfunction]
fn chamfer(
    py: Python<'_>,
    body: &Bound<'_, Body>,
    edges: Vec<PyRef<'_, Edge>>,
    distance: f64,
) -> PyResult<Body> {
    blend_edges(py, body, edges, distance, Blend::Chamfer, "chamfer")
}

/// `body` hollowed: `open_faces` removed and the rest offset into a wall of `thickness`
/// (negative: inward). No open faces gives a closed body with an inner void.
#[pyfunction]
fn shell(
    py: Python<'_>,
    body: &Bound<'_, Body>,
    open_faces: Vec<PyRef<'_, Face>>,
    thickness: f64,
) -> PyResult<Body> {
    let indices = own_indices(py, body, &open_faces, |f| (&f.body, f.index), "shell")?;
    let body = body.get();
    detach(py, || {
        let r = body.resolved()?;
        let topo = r.topo()?;
        let (copy, order) = r.body.copy_with_order(&topo.order).kernel("shell")?;
        solidcore_ops::offset::shell(&copy, &order, &indices, thickness).kernel("shell")?;
        Ok(Body::from_ops(copy))
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Face>()?;
    m.add_class::<Edge>()?;
    m.add_class::<Vertex>()?;
    m.add_class::<Shell>()?;
    m.add_function(wrap_pyfunction!(fillet, m)?)?;
    m.add_function(wrap_pyfunction!(chamfer, m)?)?;
    m.add_function(wrap_pyfunction!(shell, m)?)?;
    Ok(())
}
