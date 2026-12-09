//! Per-operation history: which faces and edges of a result came from which faces and edges of
//! the operands.
//!
//! Before an operation every face and edge of each operand's copy is tagged with (operand,
//! record index), as provenance data the kernel carries through its edits
//! ([`solidcore_ops::provenance`]): a face cut in two hands its tag to both pieces, two merged
//! hand theirs to the survivor, a copy keeps it, and where a boolean finds one operand's face
//! lying on the other's the survivor gets both. After the operation each face and edge of the
//! result is read for the tags it carries. Nothing is measured or sampled.
//!
//! The offset family (shell, thicken, offset, draft) is recorded by the kernel's own history
//! ([`solidcore_ops::history::recorded`]), which also says which face is the offset of which
//! and which wall was made along which edge.
//!
//! What a result face is:
//!
//! - `kept`: it carries one operand face, no other result face carries that one, and its
//!   surface and bounding edges are those of the operand face, number for number;
//! - `modified`: as `kept`, but its surface or edges changed (trimmed, moved);
//! - `split`: one of several result faces carrying the same operand face;
//! - `merged`: it carries several operand faces;
//! - `generated`: it carries none (a blend's round, a boolean's section face, a sweep's wall),
//!   or the kernel made it from an operand face or edge (an offset copy, a wall along an edge).
//!
//! Edges are classified the same way. Vertices have no history: the kernel carries no
//! provenance on vertices.

use std::sync::Arc;

use pyo3::prelude::*;
use solidcore_ops::history::{self as ops_history, Change, FaceOrigin, Made};
use solidcore_ops::provenance::{Carrier, Provenance, FIRST_ID};
use solidcore_ops::{self as ops, Order};
use solidcore_record::brep::{Brep as Record, Loop};

use crate::body::{Body, Topo};
use crate::errors::{gap, KResult, Kernel};

/// The provenance id the binding's history tags are stored under.
const HISTORY_ID: u64 = FIRST_ID + 0x0b1d;

const FACE: u8 = 0;
const EDGE: u8 = 1;

/// (operand, face or edge, record index).
type Tag = (u32, u8, u32);

/// What a face or edge of an operand carries through an operation: every operand entity it
/// came from.
#[derive(Clone, Debug, PartialEq)]
struct Origin(Vec<Tag>);

impl Origin {
    fn joined(&self, other: &Self) -> Self {
        let mut v = self.0.clone();
        v.extend(&other.0);
        v.sort_unstable();
        v.dedup();
        Origin(v)
    }
}

impl Provenance for Origin {
    const ID: u64 = HISTORY_ID;
    fn split(&self, child: Option<&Self>) -> Option<Self> {
        Some(child.map_or_else(|| self.clone(), |c| self.joined(c)))
    }
    fn merge(&self, result: Option<&Self>) -> Option<Self> {
        Some(result.map_or_else(|| self.clone(), |r| self.joined(r)))
    }
    fn coincident(&self, onto: Option<&Self>) -> Option<Self> {
        Some(onto.map_or_else(|| self.clone(), |o| self.joined(o)))
    }
}

/// An operand prepared for an operation: a copy of its kernel body (placed), with the copy's
/// record order and the record it was copied from.
pub(crate) struct Operand {
    pub body: ops::Body,
    pub order: Order,
    pub topo: Arc<Topo>,
}

/// A copy of `body` for an operation to consume, tagged as operand `index` when `tracked`.
pub(crate) fn operand(body: &Body, index: u32, tracked: bool, operation: &str) -> KResult<Operand> {
    let r = body.resolved()?;
    let topo = r.topo()?;
    let (copy, order) = r.body.copy_with_order(&topo.order).kernel(operation)?;
    if tracked {
        let faces = (0..topo.record.faces.len())
            .map(|i| (Carrier::Face(i), Origin(vec![(index, FACE, i as u32)])));
        let edges = (0..topo.record.edges.len())
            .map(|i| (Carrier::Edge(i), Origin(vec![(index, EDGE, i as u32)])));
        copy.attach(&order, faces.chain(edges).collect())
            .kernel(operation)?;
    }
    Ok(Operand {
        body: copy,
        order,
        topo,
    })
}

/// One relation of a result entity to an operand entity.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Relation {
    /// It lies on (is, or is a piece of) operand face or edge `index`.
    On,
    /// It is the offset of operand face `index`.
    OffsetOf,
    /// It was made along operand edge `index`.
    AlongEdge,
    /// It was swept from profile curve `index`.
    SweptFrom,
    /// It is the start cap of a sweep (index 0).
    StartCap,
    /// It is the end cap of a sweep (index 0).
    EndCap,
}

impl Relation {
    fn name(self, kind: u8) -> &'static str {
        match (self, kind) {
            (Relation::On, FACE) => "face",
            (Relation::On, _) => "edge",
            (Relation::OffsetOf, _) => "offset_of",
            (Relation::AlongEdge, _) => "along_edge",
            (Relation::SweptFrom, _) => "swept_from",
            (Relation::StartCap, _) => "start_cap",
            (Relation::EndCap, _) => "end_cap",
        }
    }
}

/// A result entity's history, as data.
#[derive(Clone, Debug)]
struct Entry {
    change: &'static str,
    /// (operand, relation, kind, index)
    origins: Vec<(u32, Relation, u8, u32)>,
}

/// What an operation's history read: per result face and edge, and the operands' sizes.
pub(crate) struct Recorded {
    faces: Vec<Entry>,
    edges: Vec<Entry>,
    operands: Vec<(usize, usize)>,
}

/// Whether result face `f` of `out` is operand face `g` of `inp`, number for number: the same
/// surface, and the same bounding edges (curve and interval), in any order.
fn same_face(out: &Record, f: usize, inp: &Record, g: usize) -> bool {
    let (Some(a), Some(b)) = (out.faces.get(f), inp.faces.get(g)) else {
        return false;
    };
    if a.surface != b.surface || a.nurbs != b.nurbs || a.loops.len() != b.loops.len() {
        return false;
    }
    let edges = |r: &Record, face: &solidcore_record::brep::Face| -> Vec<usize> {
        face.loops
            .iter()
            .flat_map(|l| match l {
                Loop::Edges { edges } => edges.iter().map(|e| e.edge as usize).collect(),
                _ => Vec::new(),
            })
            .filter(|e| *e < r.edges.len())
            .collect()
    };
    let (ea, eb) = (edges(out, a), edges(inp, b));
    if ea.len() != eb.len() {
        return false;
    }
    ea.iter()
        .all(|&i| eb.iter().any(|&j| same_edge(out, i, inp, j)))
}

/// Whether result edge `e` of `out` is operand edge `g` of `inp`, number for number.
fn same_edge(out: &Record, e: usize, inp: &Record, g: usize) -> bool {
    match (out.edges.get(e), inp.edges.get(g)) {
        (Some(a), Some(b)) => a.curve == b.curve && a.nurbs == b.nurbs && a.interval == b.interval,
        _ => false,
    }
}

/// The change of each result entity carrying `tags` (one list per entity), `same` saying
/// whether entity `i` is its one source number for number.
fn changes(tags: &[Vec<Tag>], same: impl Fn(usize, Tag) -> bool) -> Vec<Entry> {
    let mut carriers: std::collections::BTreeMap<Tag, usize> = Default::default();
    for t in tags.iter().flatten() {
        *carriers.entry(*t).or_default() += 1;
    }
    tags.iter()
        .enumerate()
        .map(|(i, t)| {
            let change = match t.as_slice() {
                [] => "generated",
                [one] if carriers.get(one).copied().unwrap_or(0) > 1 => "split",
                [one] if same(i, *one) => "kept",
                [_] => "modified",
                _ => "merged",
            };
            Entry {
                change,
                origins: t.iter().map(|&(o, k, j)| (o, Relation::On, k, j)).collect(),
            }
        })
        .collect()
}

/// The history of `result` against the records of the tagged operands, read off the tags it
/// carries.
pub(crate) fn read(
    result: &ops::Body,
    operands: &[Arc<Topo>],
    operation: &str,
) -> KResult<Recorded> {
    let (record, order) = result.to_record().kernel(operation)?;
    let carried = result.carried::<Origin>(&order).kernel(operation)?;
    let tags = |list: Vec<Option<Origin>>| -> Vec<Vec<Tag>> {
        list.into_iter()
            .map(|o| o.map_or_else(Vec::new, |o| o.0))
            .collect()
    };
    let (ftags, etags) = (tags(carried.faces), tags(carried.edges));
    let source = |o: u32| operands.get(o as usize).map(|t| &t.record);
    let faces = changes(&ftags, |i, (o, k, j)| {
        k == FACE && source(o).is_some_and(|r| same_face(&record, i, r, j as usize))
    });
    let edges = changes(&etags, |i, (o, k, j)| {
        k == EDGE && source(o).is_some_and(|r| same_edge(&record, i, r, j as usize))
    });
    Ok(Recorded {
        faces,
        edges,
        operands: operands
            .iter()
            .map(|t| (t.record.faces.len(), t.record.edges.len()))
            .collect(),
    })
}

/// `op`, an edit of the operand's copy in place, recorded by the kernel's own history, read as
/// the offset family's (`made`).
pub(crate) fn recorded(
    operand: &Operand,
    made: Made<'_>,
    operation: &str,
    op: impl FnOnce() -> solidcore_ops::Result<()>,
) -> KResult<Recorded> {
    let h = ops_history::recorded(&operand.body, &operand.order, made, op).kernel(operation)?;
    let (record, _) = operand.body.to_record().kernel(operation)?;
    let faces = h
        .faces
        .iter()
        .enumerate()
        .map(|(i, f)| Entry {
            change: match (f.change, f.origins.as_slice()) {
                // the kernel's "kept" is identity only: a face trimmed (a shell's opened face
                // left as a rim) is modified
                (Change::Kept, [FaceOrigin::Face(j)])
                    if same_face(&record, i, &operand.topo.record, *j) =>
                {
                    "kept"
                }
                (Change::Kept, _) => "modified",
                (Change::Modified, _) => "modified",
                (Change::Split, _) => "split",
                (Change::Merged, _) => "merged",
                _ => "generated",
            },
            origins: f
                .origins
                .iter()
                .map(|o| match *o {
                    FaceOrigin::Face(i) => (0, Relation::On, FACE, i as u32),
                    FaceOrigin::OffsetOf(i) => (0, Relation::OffsetOf, FACE, i as u32),
                    FaceOrigin::AlongEdge(i) => (0, Relation::AlongEdge, EDGE, i as u32),
                })
                .collect(),
        })
        .collect();
    let etags: Vec<Vec<Tag>> = h
        .edges
        .iter()
        .map(|e| e.iter().map(|&i| (0, EDGE, i as u32)).collect())
        .collect();
    let edges = changes(&etags, |i, (_, _, j)| {
        same_edge(&record, i, &operand.topo.record, j as usize)
    });
    Ok(Recorded {
        faces,
        edges,
        operands: vec![(
            operand.topo.record.faces.len(),
            operand.topo.record.edges.len(),
        )],
    })
}

/// The history of a controlled sweep: each wall swept from a profile curve, the caps.
pub(crate) fn swept(
    result: &ops::Body,
    faces: &solidcore_ops::sweep::controlled::SweptFaces,
    curves: usize,
    operation: &str,
) -> KResult<Recorded> {
    let (record, _) = result.to_record().kernel(operation)?;
    let mut entries: Vec<Entry> = (0..record.faces.len())
        .map(|_| Entry {
            change: "generated",
            origins: Vec::new(),
        })
        .collect();
    let mut put = |face: usize, relation: Relation, index: usize| {
        if let Some(e) = entries.get_mut(face) {
            e.origins.push((0, relation, 2, index as u32));
        }
    };
    for &f in &faces.start {
        put(f, Relation::StartCap, 0);
    }
    for &f in &faces.end {
        put(f, Relation::EndCap, 0);
    }
    for &(f, c) in &faces.walls {
        put(f, Relation::SweptFrom, c);
    }
    let edges = (0..record.edges.len())
        .map(|_| Entry {
            change: "generated",
            origins: Vec::new(),
        })
        .collect();
    Ok(Recorded {
        faces: entries,
        edges,
        operands: vec![(curves, 0)],
    })
}

type PyOrigin = (u32, &'static str, u32);

fn py_origins(e: &Entry) -> Vec<PyOrigin> {
    e.origins
        .iter()
        .map(|&(o, r, k, i)| (o, r.name(k), i))
        .collect()
}

/// Which faces and edges of an operation's result came from which of its operands.
///
/// Indices are record indices: of the result's faces and edges (`body.faces()[i]`) and of
/// each operand's (operand 0 is the first body the operation took, then its tools in order).
#[pyclass(frozen, module = "solidcore_py")]
pub struct History {
    rec: Recorded,
}

impl History {
    pub(crate) fn new(rec: Recorded) -> History {
        History { rec }
    }
}

fn entries_from(list: &[Entry], operand: u32, kind: u8, index: u32) -> Vec<usize> {
    list.iter()
        .enumerate()
        .filter(|(_, e)| {
            e.origins
                .iter()
                .any(|&(o, _, k, i)| o == operand && k == kind && i == index)
        })
        .map(|(n, _)| n)
        .collect()
}

#[pymethods]
impl History {
    /// What became of each result face: `"kept"`, `"modified"`, `"split"`, `"merged"` or
    /// `"generated"`.
    #[getter]
    fn face_changes(&self) -> Vec<&'static str> {
        self.rec.faces.iter().map(|e| e.change).collect()
    }

    /// What became of each result edge, as for faces.
    #[getter]
    fn edge_changes(&self) -> Vec<&'static str> {
        self.rec.edges.iter().map(|e| e.change).collect()
    }

    /// Per result face, where it came from: `(operand, relation, index)`, the relation
    /// `"face"` (it lies on operand face `index`), `"offset_of"` (the offset of operand face
    /// `index`), `"along_edge"` (made along operand edge `index`), `"swept_from"` (swept from
    /// profile curve `index`), `"start_cap"` or `"end_cap"`.
    #[getter]
    fn face_origins(&self) -> Vec<Vec<PyOrigin>> {
        self.rec.faces.iter().map(py_origins).collect()
    }

    /// Per result edge, where it came from: `(operand, "edge", index)`.
    #[getter]
    fn edge_origins(&self) -> Vec<Vec<PyOrigin>> {
        self.rec.edges.iter().map(py_origins).collect()
    }

    /// The face and edge counts of each operand.
    #[getter]
    fn operands(&self) -> Vec<(usize, usize)> {
        self.rec.operands.clone()
    }

    /// Result faces that are new: generated, or changed from their operand face (everything
    /// but `"kept"`). This is what a modelling history calls the faces an operation made.
    fn new_faces(&self) -> Vec<usize> {
        new(&self.rec.faces)
    }

    /// Result edges that are new, as for faces.
    fn new_edges(&self) -> Vec<usize> {
        new(&self.rec.edges)
    }

    /// Result faces made from nothing the operands name (rounds, section faces, sweep walls
    /// with no profile trace).
    fn generated_faces(&self) -> Vec<usize> {
        generated(&self.rec.faces)
    }

    /// Result edges made from nothing the operands name.
    fn generated_edges(&self) -> Vec<usize> {
        generated(&self.rec.edges)
    }

    /// The faces of operand `operand` that no result face comes from.
    fn deleted_faces(&self, operand: u32) -> Vec<usize> {
        deleted(&self.rec.faces, operand, FACE, self.count(operand, true))
    }

    /// The edges of operand `operand` that no result edge comes from.
    fn deleted_edges(&self, operand: u32) -> Vec<usize> {
        deleted(&self.rec.edges, operand, EDGE, self.count(operand, false))
    }

    /// The result faces that come from face `face` of operand `operand` (kept, modified, split,
    /// merged or offset from it).
    fn faces_from_face(&self, operand: u32, face: u32) -> Vec<usize> {
        entries_from(&self.rec.faces, operand, FACE, face)
    }

    /// The result faces made from edge `edge` of operand `operand` (a wall along it).
    fn faces_from_edge(&self, operand: u32, edge: u32) -> Vec<usize> {
        entries_from(&self.rec.faces, operand, EDGE, edge)
    }

    /// The result edges that come from edge `edge` of operand `operand`.
    fn edges_from_edge(&self, operand: u32, edge: u32) -> Vec<usize> {
        entries_from(&self.rec.edges, operand, EDGE, edge)
    }

    /// Vertex history: the kernel carries no provenance on vertices, so this always raises
    /// `KernelGapError`.
    fn vertex_changes(&self, py: Python<'_>) -> PyResult<()> {
        Err(gap(
            "vertex_changes",
            "per-operation history of vertices (the kernel's provenance covers faces and edges)",
        )
        .into_py(py))
    }

    fn __repr__(&self) -> String {
        format!(
            "<History {} faces ({} new), {} edges ({} new)>",
            self.rec.faces.len(),
            new(&self.rec.faces).len(),
            self.rec.edges.len(),
            new(&self.rec.edges).len()
        )
    }
}

impl History {
    fn count(&self, operand: u32, faces: bool) -> usize {
        self.rec
            .operands
            .get(operand as usize)
            .map_or(0, |(f, e)| if faces { *f } else { *e })
    }
}

fn new(list: &[Entry]) -> Vec<usize> {
    list.iter()
        .enumerate()
        .filter(|(_, e)| e.change != "kept")
        .map(|(i, _)| i)
        .collect()
}

fn generated(list: &[Entry]) -> Vec<usize> {
    list.iter()
        .enumerate()
        .filter(|(_, e)| e.change == "generated")
        .map(|(i, _)| i)
        .collect()
}

fn deleted(list: &[Entry], operand: u32, kind: u8, count: usize) -> Vec<usize> {
    let mut seen = vec![false; count];
    for e in list {
        for &(o, _, k, i) in &e.origins {
            if o == operand && k == kind {
                if let Some(s) = seen.get_mut(i as usize) {
                    *s = true;
                }
            }
        }
    }
    seen.iter()
        .enumerate()
        .filter(|(_, s)| !**s)
        .map(|(i, _)| i)
        .collect()
}

/// A result with its history when one was asked for, as Python receives it: the body alone,
/// or `(body, history)`.
pub(crate) fn returned(
    py: Python<'_>,
    body: Option<Body>,
    history: Option<Recorded>,
) -> PyResult<Py<PyAny>> {
    let body = match body {
        Some(b) => Py::new(py, b)?.into_any(),
        None => py.None(),
    };
    Ok(match history {
        Some(h) => (body, Py::new(py, History::new(h))?)
            .into_pyobject(py)?
            .into_any()
            .unbind(),
        None => body,
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<History>()
}
