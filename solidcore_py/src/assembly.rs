//! STEP assemblies: a tree of named, coloured, placed products written through
//! `solidcore_step::write::product` and read back with the product structure
//! (`solidcore_record::step::product`), the solids (`solidcore_step::topology`) and their
//! placements (`solidcore_ops::step_assembly`).
//!
//! A [`StepNode`] is one product: its own bodies ([`StepBody`]: a body with a name, a colour,
//! colours of single faces and a presentation layer) and its placed children. The same node
//! used as a child more than once is one product with several occurrences, so instances are
//! written once. A body whose kernel body is shared with another body of the tree, and whose
//! placement is a rigid motion, is written once as a part of its own and placed by an
//! occurrence.
//!
//! Reading builds the same tree: one node per product definition (shared between its
//! occurrences), each child with the placement of its occurrence relative to its parent, each
//! body with the placement its mapped items give it, and every body of one solid item sharing
//! one kernel body.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::types::{PyList, PyTuple};
use solidcore_ops::{affine, placed_bodies, Error, PlacedBody};
use solidcore_record::step::product::{
    self, BodyKind, Colour as ReadColour, Item, ItemKind, ProductStructure, Representation,
    StyledItem,
};
use solidcore_record::step::units::{Context, Units};
use solidcore_step::write::product::{
    products, Colour, ExportBody, ExportError, ExportProduct, Header,
};
use solidcore_step::{p21, topology};

use crate::body::{kind_of, Body, Resolved, Topo};
use crate::errors::{argument, detach, failure, gap, value_error, KResult, Kernel};
use crate::place::{self, Matrix};

/// A colour as Python gives it: red, green, blue and opacity, each from 0 to 1.
type Rgba = (f64, f64, f64, f64);

fn step_error(operation: &str, why: String) -> crate::errors::Failure {
    failure(operation, Error::Record(why))
}

fn rgba(values: Vec<f64>) -> PyResult<Rgba> {
    match values.as_slice() {
        [r, g, b] => Ok((*r, *g, *b, 1.0)),
        [r, g, b, a] => Ok((*r, *g, *b, *a)),
        _ => Err(value_error(
            "a colour is three or four numbers: red, green, blue and opacity",
        )),
    }
}

/// A body of a STEP product with its name, colour, face colours and layer.
#[pyclass(frozen, module = "solidcore_py")]
pub struct StepBody {
    body: Py<Body>,
    name: String,
    color: Option<Rgba>,
    face_colors: BTreeMap<usize, Rgba>,
    layer: String,
    notes: Vec<String>,
}

#[pymethods]
impl StepBody {
    /// `body` named `name`, coloured `color` (red, green, blue and opacity from 0 to 1; three
    /// numbers are opaque), with `face_colors` mapping a face index (`Body.faces()` order) to a
    /// colour of its own, on presentation layer `layer` (empty for none).
    #[new]
    #[pyo3(signature = (body, name = String::new(), color = None, face_colors = None, layer = String::new()))]
    fn new(
        body: Py<Body>,
        name: String,
        color: Option<Vec<f64>>,
        face_colors: Option<BTreeMap<usize, Vec<f64>>>,
        layer: String,
    ) -> PyResult<StepBody> {
        Ok(StepBody {
            body,
            name,
            color: color.map(rgba).transpose()?,
            face_colors: face_colors
                .unwrap_or_default()
                .into_iter()
                .map(|(f, c)| Ok((f, rgba(c)?)))
                .collect::<PyResult<_>>()?,
            layer,
            notes: Vec::new(),
        })
    }

    /// The body.
    #[getter]
    fn body(&self, py: Python<'_>) -> Py<Body> {
        self.body.clone_ref(py)
    }

    /// The body's name: its solid's name in the file.
    #[getter]
    fn name(&self) -> &str {
        &self.name
    }

    /// The colour of the whole body, if it has one: (red, green, blue, opacity).
    #[getter]
    fn color(&self) -> Option<Rgba> {
        self.color
    }

    /// The faces with colours of their own: face index to (red, green, blue, opacity).
    #[getter]
    fn face_colors(&self) -> BTreeMap<usize, Rgba> {
        self.face_colors.clone()
    }

    /// The presentation layer, empty for none.
    #[getter]
    fn layer(&self) -> &str {
        &self.layer
    }

    /// What the reader repaired or noted while building the body (empty for a body not read
    /// from a file).
    #[getter]
    fn notes(&self) -> Vec<String> {
        self.notes.clone()
    }

    fn __repr__(&self) -> String {
        format!("<StepBody {:?}>", self.name)
    }
}

/// A child of a STEP product: a product and its occurrence's placement and name.
struct Child {
    node: Py<StepNode>,
    /// Python's convention (`p' = M @ p`); `None` for the identity.
    placement: Option<[[f64; 4]; 4]>,
    name: String,
}

/// A STEP product: a part or an assembly, with its own bodies and placed children.
#[pyclass(frozen, module = "solidcore_py")]
pub struct StepNode {
    name: String,
    bodies: Vec<Py<StepBody>>,
    children: Vec<Child>,
    color: Option<Rgba>,
}

fn extract_child(item: &Bound<'_, PyAny>) -> PyResult<Child> {
    if let Ok(node) = item.cast::<StepNode>() {
        return Ok(Child {
            node: node.clone().unbind(),
            placement: None,
            name: String::new(),
        });
    }
    let tuple = item
        .cast::<PyTuple>()
        .map_err(|_| value_error("a child is a StepNode or a tuple (StepNode, placement, name)"))?;
    let node = tuple.get_item(0)?.cast::<StepNode>()?.clone().unbind();
    let placement = match tuple.len() {
        1 => None,
        _ => tuple.get_item(1)?.extract::<Option<[[f64; 4]; 4]>>()?,
    };
    let name = match tuple.len() {
        0..=2 => String::new(),
        _ => tuple.get_item(2)?.extract::<String>()?,
    };
    Ok(Child {
        node,
        placement,
        name,
    })
}

fn extract_body(item: &Bound<'_, PyAny>) -> PyResult<Py<StepBody>> {
    if let Ok(b) = item.cast::<StepBody>() {
        return Ok(b.clone().unbind());
    }
    let body = item
        .cast::<Body>()
        .map_err(|_| value_error("a body of a StepNode is a Body or a StepBody"))?
        .clone()
        .unbind();
    Py::new(
        item.py(),
        StepBody {
            body,
            name: String::new(),
            color: None,
            face_colors: BTreeMap::new(),
            layer: String::new(),
            notes: Vec::new(),
        },
    )
}

#[pymethods]
impl StepNode {
    /// A product named `name` holding `bodies` (each a `Body` or a `StepBody`) in its own
    /// frame, and `children`, each a `StepNode` or a tuple `(node, placement, name)`: the
    /// occurrence's placement in this product (`p' = M @ p`, a rotation and a translation;
    /// `None` for none) and its name. A node used as a child more than once is one product with
    /// several occurrences. `color` is the colour of the node's bodies that have none of their
    /// own.
    #[new]
    #[pyo3(signature = (name = String::new(), bodies = None, children = None, color = None))]
    fn new(
        name: String,
        bodies: Option<Vec<Bound<'_, PyAny>>>,
        children: Option<Vec<Bound<'_, PyAny>>>,
        color: Option<Vec<f64>>,
    ) -> PyResult<StepNode> {
        Ok(StepNode {
            name,
            bodies: bodies
                .unwrap_or_default()
                .iter()
                .map(extract_body)
                .collect::<PyResult<_>>()?,
            children: children
                .unwrap_or_default()
                .iter()
                .map(extract_child)
                .collect::<PyResult<_>>()?,
            color: color.map(rgba).transpose()?,
        })
    }

    /// The product's name.
    #[getter]
    fn name(&self) -> &str {
        &self.name
    }

    /// The product's own bodies.
    #[getter]
    fn bodies(&self, py: Python<'_>) -> Vec<Py<StepBody>> {
        self.bodies.iter().map(|b| b.clone_ref(py)).collect()
    }

    /// The children: `(node, placement or None, occurrence name)`.
    #[getter]
    fn children<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        let items = self
            .children
            .iter()
            .map(|c| (c.node.clone_ref(py), c.placement, c.name.clone()).into_pyobject(py))
            .collect::<PyResult<Vec<_>>>()?;
        PyList::new(py, items)
    }

    /// The colour of the node's bodies that have none of their own.
    #[getter]
    fn color(&self) -> Option<Rgba> {
        self.color
    }

    fn __repr__(&self) -> String {
        format!(
            "<StepNode {:?}: {} bodies, {} children>",
            self.name,
            self.bodies.len(),
            self.children.len()
        )
    }
}

// ---------------------------------------------------------------------------------------------
// Writing

/// A body to write, as gathered from the tree with the interpreter held.
struct BodyIn {
    body: Py<Body>,
    name: String,
    color: Option<Rgba>,
    faces: Vec<(usize, Rgba)>,
    layer: String,
}

/// A product to write.
struct NodeIn {
    name: String,
    bodies: Vec<BodyIn>,
    /// (index into the products, placement in the kernel's convention, occurrence name)
    children: Vec<(usize, Option<Matrix>, String)>,
}

/// Flatten the product graph under `node` into `out`, one entry per distinct node.
fn gather(
    py: Python<'_>,
    node: &Py<StepNode>,
    seen: &mut HashMap<usize, usize>,
    path: &mut Vec<usize>,
    out: &mut Vec<NodeIn>,
) -> PyResult<usize> {
    let key = node.as_ptr() as usize;
    if path.contains(&key) {
        return Err(value_error("a StepNode contains itself"));
    }
    if let Some(&i) = seen.get(&key) {
        return Ok(i);
    }
    let n = node.get();
    let index = out.len();
    seen.insert(key, index);
    out.push(NodeIn {
        name: n.name.clone(),
        bodies: n
            .bodies
            .iter()
            .map(|b| {
                let b = b.get();
                BodyIn {
                    body: b.body.clone_ref(py),
                    name: b.name.clone(),
                    color: b.color.or(n.color),
                    faces: b.face_colors.iter().map(|(f, c)| (*f, *c)).collect(),
                    layer: b.layer.clone(),
                }
            })
            .collect(),
        children: Vec::new(),
    });
    path.push(key);
    let mut children = Vec::new();
    for c in &n.children {
        let child = gather(py, &c.node, seen, path, out)?;
        children.push((child, c.placement.map(place::from_python), c.name.clone()));
    }
    path.pop();
    if let Some(slot) = out.get_mut(index) {
        slot.children = children;
    }
    Ok(index)
}

fn colour(operation: &str, c: Rgba) -> KResult<Colour> {
    let (r, g, b, a) = c;
    if ![r, g, b, a].iter().all(|x| (0.0..=1.0).contains(x)) {
        return Err(argument(operation));
    }
    // STEP holds colours as single-precision numbers.
    #[allow(clippy::cast_possible_truncation)]
    Ok(Colour {
        rgb: [r as f32, g as f32, b as f32],
        opacity: a as f32,
        name: String::new(),
    })
}

/// A rotation and a translation, as STEP places occurrences.
fn proper_rigid(m: &Matrix) -> bool {
    affine::is_rigid(m, 1e-9, 1e-9) && affine::linear_determinant(m) > 0.0
}

/// What a body of the tree is written as.
enum Written {
    /// Its record in its node's product.
    Here(Arc<Topo>),
    /// An occurrence of a part product of its own (index into the part list), placed.
    Instance(usize, Matrix),
}

/// One part product made for a kernel body shared by several bodies of the tree.
struct Part {
    topo: Arc<Topo>,
    name: String,
    color: Option<Rgba>,
    faces: Vec<(usize, Rgba)>,
    layer: String,
}

type PartKey = (
    usize,
    String,
    Option<[u64; 4]>,
    Vec<(usize, [u64; 4])>,
    String,
);

fn bits(c: Rgba) -> [u64; 4] {
    [c.0.to_bits(), c.1.to_bits(), c.2.to_bits(), c.3.to_bits()]
}

fn export_body<'a>(
    operation: &str,
    topo: &'a Topo,
    name: &str,
    color: Option<Rgba>,
    faces: &[(usize, Rgba)],
    layer: &str,
) -> KResult<ExportBody<'a>> {
    if kind_of(&topo.record) == "wire" {
        return Err(gap(operation, "STEP export of wire bodies (curves)"));
    }
    Ok(ExportBody {
        name: name.to_owned(),
        record: &topo.record,
        color: color.map(|c| colour(operation, c)).transpose()?,
        faces: faces
            .iter()
            .map(|(f, c)| Ok((*f, colour(operation, *c)?)))
            .collect::<KResult<_>>()?,
        layer: layer.to_owned(),
    })
}

fn write_tree(nodes: &[NodeIn], header: &Header) -> KResult<String> {
    const OP: &str = "export_step_assembly";
    // How many bodies of the tree use each kernel body.
    let mut uses: HashMap<usize, usize> = HashMap::new();
    for n in nodes {
        for b in &n.bodies {
            *uses
                .entry(Arc::as_ptr(b.body.get().base()) as usize)
                .or_default() += 1;
        }
    }
    let mut parts: Vec<Part> = Vec::new();
    let mut part_of: HashMap<PartKey, usize> = HashMap::new();
    let mut written: Vec<Vec<Written>> = Vec::with_capacity(nodes.len());
    for n in nodes {
        let mut list = Vec::with_capacity(n.bodies.len());
        for b in &n.bodies {
            let body = b.body.get();
            let base = body.base();
            let key = Arc::as_ptr(base) as usize;
            let m = body.placement_matrix();
            let shared = uses.get(&key).copied().unwrap_or(0) > 1;
            let rigid = m.as_ref().is_none_or(proper_rigid);
            if shared && rigid {
                let k: PartKey = (
                    key,
                    b.name.clone(),
                    b.color.map(bits),
                    b.faces.iter().map(|(f, c)| (*f, bits(*c))).collect(),
                    b.layer.clone(),
                );
                let index = match part_of.get(&k) {
                    Some(&i) => i,
                    None => {
                        parts.push(Part {
                            topo: base.topo()?,
                            name: b.name.clone(),
                            color: b.color,
                            faces: b.faces.clone(),
                            layer: b.layer.clone(),
                        });
                        part_of.insert(k, parts.len() - 1);
                        parts.len() - 1
                    }
                };
                list.push(Written::Instance(index, m.unwrap_or(IDENTITY)));
            } else {
                list.push(Written::Here(body.topo()?));
            }
        }
        written.push(list);
    }
    let mut out: Vec<ExportProduct<'_>> = Vec::with_capacity(nodes.len() + parts.len());
    for (n, list) in nodes.iter().zip(&written) {
        let mut bodies = Vec::new();
        let mut children: Vec<(usize, [[f64; 4]; 4], String)> = n
            .children
            .iter()
            .map(|(c, m, name)| (*c, m.unwrap_or(IDENTITY), name.clone()))
            .collect();
        for (b, w) in n.bodies.iter().zip(list) {
            match w {
                Written::Here(topo) => {
                    bodies.push(export_body(OP, topo, &b.name, b.color, &b.faces, &b.layer)?);
                }
                Written::Instance(part, m) => {
                    children.push((nodes.len() + part, *m, b.name.clone()));
                }
            }
        }
        out.push(ExportProduct {
            name: n.name.clone(),
            bodies,
            children,
        });
    }
    for p in &parts {
        out.push(ExportProduct {
            name: p.name.clone(),
            bodies: vec![export_body(
                OP, &p.topo, &p.name, p.color, &p.faces, &p.layer,
            )?],
            children: Vec::new(),
        });
    }
    products(&out, 0, header).map_err(|e| match e {
        ExportError::Nothing => failure(OP, Error::Empty),
        ExportError::NotRigid => failure(
            OP,
            Error::Refused {
                operation: "export_step_assembly",
                reason: "an occurrence's placement is not a rotation and a translation",
            },
        ),
        ExportError::Colour { .. } | ExportError::Face { .. } => argument(OP),
        other => step_error(OP, other.to_string()),
    })
}

const IDENTITY: Matrix = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

/// STEP (AP242) text of the product tree under `root`: names, colours, layers and placed,
/// shared instances.
#[pyfunction]
#[pyo3(signature = (
    root, *, file_name = "model.step", author = "", organization = "", description = "",
    time_stamp = "", system = "solidcore_py",
))]
#[allow(clippy::too_many_arguments)]
fn export_step_assembly(
    py: Python<'_>,
    root: Py<StepNode>,
    file_name: &str,
    author: &str,
    organization: &str,
    description: &str,
    time_stamp: &str,
    system: &str,
) -> PyResult<String> {
    let mut nodes = Vec::new();
    gather(py, &root, &mut HashMap::new(), &mut Vec::new(), &mut nodes)?;
    let header = Header {
        file_name: file_name.to_owned(),
        time_stamp: time_stamp.to_owned(),
        author: author.to_owned(),
        organization: organization.to_owned(),
        description: description.to_owned(),
        preprocessor_version: format!("solidcore_py {}", env!("CARGO_PKG_VERSION")),
        originating_system: system.to_owned(),
    };
    detach(py, || write_tree(&nodes, &header))
}

// ---------------------------------------------------------------------------------------------
// Reading

/// A solid read from the file.
struct ReadSolid {
    name: String,
    body: Arc<Resolved>,
    /// The file's face entity of each record face.
    face_origin: Vec<u64>,
    notes: Vec<String>,
}

/// A body of a product read from the file.
struct BodyOut {
    item: u64,
    /// Placement in the product (kernel convention), `None` for the identity.
    placement: Option<Matrix>,
}

/// A product read from the file.
struct NodeOut {
    name: String,
    bodies: Vec<BodyOut>,
    /// (product definition, placement in the parent, occurrence name)
    children: Vec<(usize, Option<Matrix>, String)>,
}

struct Tree {
    solids: HashMap<u64, ReadSolid>,
    colours: HashMap<u64, Rgba>,
    /// One per product definition; `None` for a definition no root reaches.
    nodes: Vec<Option<NodeOut>>,
    roots: Vec<usize>,
}

fn read_colour(c: &ReadColour) -> Option<[f64; 3]> {
    match c {
        ReadColour::Rgb { rgb, .. } => Some(*rgb),
        ReadColour::PreDefined { rgb, .. } => *rgb,
    }
}

fn style_colour(s: &StyledItem) -> Option<Rgba> {
    for surface in &s.surface {
        if let Some(rgb) = surface
            .fill
            .as_ref()
            .or(surface.rendering.as_ref())
            .and_then(read_colour)
        {
            let opacity = 1.0 - surface.transparency.unwrap_or(0.0).clamp(0.0, 1.0);
            return Some((rgb[0], rgb[1], rgb[2], opacity));
        }
    }
    s.curve
        .iter()
        .find_map(read_colour)
        .map(|rgb| (rgb[0], rgb[1], rgb[2], 1.0))
}

/// The colour of each styled item, overriding styles applied after the others.
fn colours(structure: &ProductStructure) -> HashMap<u64, Rgba> {
    let mut out = HashMap::new();
    for overriding in [false, true] {
        for s in &structure.styles {
            if s.overrides.is_some() != overriding {
                continue;
            }
            if let Some(c) = style_colour(s) {
                if overriding {
                    out.insert(s.item, c);
                } else {
                    out.entry(s.item).or_insert(c);
                }
            }
        }
    }
    out
}

/// The entity id that marks where definition `d`'s instance starts in the expanded structure.
fn sentinel(d: usize) -> u64 {
    u64::MAX - d as u64
}

/// The local placement `world · parent⁻¹` (row-vector convention: `world = local · parent`),
/// `None` for the identity.
fn local(world: &Matrix, parent: &Matrix) -> KResult<Option<Matrix>> {
    let inv = affine::inverse(parent).kernel("import_step_assembly")?;
    let m = affine::then(world, &inv).kernel("import_step_assembly")?;
    Ok((!place::is_identity(&m)).then_some(m))
}

/// Walks the expanded structure in the order `placed_bodies` emits it.
struct Expand<'a> {
    structure: &'a ProductStructure,
    children: Vec<Vec<usize>>,
    placed: std::iter::Peekable<std::vec::IntoIter<PlacedBody>>,
    /// The least mark: entity ids from here up are the marks `u64::MAX - d`.
    first: u64,
    nodes: Vec<Option<NodeOut>>,
}

impl Expand<'_> {
    fn definition(&mut self, d: usize) -> KResult<Matrix> {
        const OP: &str = "import_step_assembly";
        let start = self
            .placed
            .next()
            .filter(|p| p.entity == sentinel(d))
            .ok_or_else(|| {
                step_error(OP, "the product structure did not expand as walked".into())
            })?;
        let world = start.transform;
        let first_visit = self.nodes.get(d).is_some_and(Option::is_none);
        let mut bodies = Vec::new();
        while let Some(p) = self.placed.next_if(|p| p.entity < self.first) {
            if first_visit {
                bodies.push(BodyOut {
                    item: p.entity,
                    placement: local(&p.transform, &world)?,
                });
            }
        }
        let mut children = Vec::new();
        for o in self.children.get(d).cloned().unwrap_or_default() {
            let Some(occurrence) = self.structure.occurrences.get(o) else {
                continue;
            };
            let child = occurrence.child;
            let w = self.definition(child)?;
            if first_visit {
                let name = if occurrence.name.is_empty() {
                    occurrence.id.clone()
                } else {
                    occurrence.name.clone()
                };
                children.push((child, local(&w, &world)?, name));
            }
        }
        if first_visit {
            let name = self
                .structure
                .definitions
                .get(d)
                .and_then(|def| self.structure.products.get(def.product))
                .map(|p| p.name.clone())
                .unwrap_or_default();
            if let Some(slot) = self.nodes.get_mut(d) {
                *slot = Some(NodeOut {
                    name,
                    bodies,
                    children,
                });
            }
        }
        Ok(world)
    }
}

fn read_tree(text: &str) -> KResult<Tree> {
    const OP: &str = "import_step_assembly";
    let exchange = p21::parse(text).map_err(|e| step_error(OP, e.to_string()))?;
    let read = topology::read_solids(&exchange);
    if let Some(f) = read.failures.first() {
        return Err(step_error(
            OP,
            format!("STEP entity #{}: {}", f.item, f.message),
        ));
    }
    let structure = product::read(&exchange).map_err(|e| step_error(OP, e.to_string()))?;
    let mut solids = HashMap::new();
    let mut order = Vec::new();
    for solid in read.solids {
        let (body, _) = solidcore_ops::Body::from_record(&solid.brep, false).kernel(OP)?;
        order.push(solid.item);
        solids.insert(
            solid.item,
            ReadSolid {
                name: solid.name,
                body: Resolved::new(body),
                face_origin: solid.face_origin,
                notes: solid.notes,
            },
        );
    }
    let colours = colours(&structure);
    let defs = structure.definitions.len();
    if structure.roots.is_empty() || defs == 0 {
        // No product structure: every solid is a body of one product.
        let node = NodeOut {
            name: String::new(),
            bodies: order
                .into_iter()
                .map(|item| BodyOut {
                    item,
                    placement: None,
                })
                .collect(),
            children: Vec::new(),
        };
        return Ok(Tree {
            solids,
            colours,
            nodes: vec![Some(node)],
            roots: vec![0],
        });
    }
    // Mark where each definition's instance starts: a body item of an entity id the file cannot
    // have, in a representation of its own, walked before the definition's other shapes.
    let mut marked = structure.clone();
    for d in 0..defs {
        marked.representations.push(Representation {
            entity: 0,
            kind: "SHAPE_REPRESENTATION".into(),
            name: String::new(),
            items: vec![Item {
                entity: sentinel(d),
                name: String::new(),
                kind: ItemKind::Body(BodyKind::ManifoldSolidBrep),
            }],
            context: None,
            units: Context {
                units: Units { len: 1.0, ang: 1.0 },
                uncertainty: None,
            },
        });
        let rep = marked.representations.len() - 1;
        if let Some(def) = marked.definitions.get_mut(d) {
            def.shapes.push(rep);
        }
    }
    let placed = placed_bodies(&marked).map_err(|e| step_error(OP, e))?;
    let mut children = vec![Vec::new(); defs];
    for (i, o) in structure.occurrences.iter().enumerate() {
        if let Some(list) = children.get_mut(o.parent) {
            list.push(i);
        }
    }
    let mut walk = Expand {
        structure: &structure,
        children,
        placed: placed.into_iter().peekable(),
        first: sentinel(defs - 1),
        nodes: (0..defs).map(|_| None).collect(),
    };
    for &root in &structure.roots {
        walk.definition(root)?;
    }
    if walk.placed.next().is_some() {
        return Err(step_error(
            OP,
            "the product structure did not expand as walked".into(),
        ));
    }
    let roots = structure.roots.clone();
    Ok(Tree {
        solids,
        colours,
        nodes: walk.nodes,
        roots,
    })
}

fn make_node(
    py: Python<'_>,
    tree: &Tree,
    d: usize,
    made: &mut HashMap<usize, Py<StepNode>>,
) -> PyResult<Py<StepNode>> {
    if let Some(n) = made.get(&d) {
        return Ok(n.clone_ref(py));
    }
    let Some(Some(node)) = tree.nodes.get(d) else {
        return Err(value_error("a product the file's structure does not reach"));
    };
    let mut bodies = Vec::new();
    for b in &node.bodies {
        let Some(solid) = tree.solids.get(&b.item) else {
            continue;
        };
        let body = Py::new(py, Body::placed(Arc::clone(&solid.body), b.placement))?;
        let face_colors = solid
            .face_origin
            .iter()
            .enumerate()
            .filter_map(|(f, e)| tree.colours.get(e).map(|c| (f, *c)))
            .collect();
        bodies.push(Py::new(
            py,
            StepBody {
                body,
                name: solid.name.clone(),
                color: tree.colours.get(&b.item).copied(),
                face_colors,
                layer: String::new(),
                notes: solid.notes.clone(),
            },
        )?);
    }
    let mut children = Vec::new();
    for (c, m, name) in &node.children {
        children.push(Child {
            node: make_node(py, tree, *c, made)?,
            placement: m.as_ref().map(place::to_python),
            name: name.clone(),
        });
    }
    let made_node = Py::new(
        py,
        StepNode {
            name: node.name.clone(),
            bodies,
            children,
            color: None,
        },
    )?;
    made.insert(d, made_node.clone_ref(py));
    Ok(made_node)
}

/// The product trees of STEP `text`, one per root product: each node a product definition
/// (shared between its occurrences), each child placed relative to its parent, each body with
/// its name, colour, face colours and the repairs the reader made, and the bodies of one solid
/// sharing one kernel body. A file without product structure is one node holding every solid.
#[pyfunction]
fn import_step_assembly(py: Python<'_>, text: &str) -> PyResult<Vec<Py<StepNode>>> {
    let tree = detach(py, || read_tree(text))?;
    let mut made = HashMap::new();
    tree.roots
        .iter()
        .map(|&r| make_node(py, &tree, r, &mut made))
        .collect()
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<StepBody>()?;
    m.add_class::<StepNode>()?;
    m.add_function(wrap_pyfunction!(export_step_assembly, m)?)?;
    m.add_function(wrap_pyfunction!(import_step_assembly, m)?)
}
