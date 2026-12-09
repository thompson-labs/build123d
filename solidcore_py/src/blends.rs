//! Blends beyond the plain fillet and chamfer: a size per edge, the blend kinds (round,
//! curvature-continuous, chord-sized, chamfer), how rounds turn and chamfers close at corners,
//! corner setbacks, two-distance and distance-angle chamfers, variable-radius rounds, and the
//! largest size that builds. Every one is the kernel's ([`solidcore_ops::blend`]); a size that
//! does not fit raises `KernelRefusalError` with the largest that fits in `fit` where the kernel
//! finds it.

use pyo3::prelude::*;
use solidcore_ops::blend::{
    blend_ordered, chamfer_sides_ordered_with, fillet_variable_ordered_with, largest_that_fits,
    Blend, BlendOptions, ChamferCorner, ChamferSecond, Corners, FitRefusal, SetBack, Turn,
    FIT_CANDIDATES,
};
use solidcore_ops::body::Contract;
use solidcore_ops::Error;

use crate::body::Body;
use crate::errors::{argument, detach, failure, value_error, KResult, Kernel};
use crate::history::{self, operand, returned};
use crate::op_args::{view_index, view_indices};

fn kind_of(kind: &str) -> PyResult<Blend> {
    match kind {
        "round" => Ok(Blend::Round),
        "curvature" => Ok(Blend::Curvature),
        "chord" => Ok(Blend::Chord),
        "chamfer" => Ok(Blend::Chamfer),
        _ => Err(value_error(
            "kind must be 'round', 'curvature', 'chord' or 'chamfer'",
        )),
    }
}

fn turn_of(turn: &str) -> PyResult<Turn> {
    match turn {
        "mitre" => Ok(Turn::Mitre),
        "swept" => Ok(Turn::Swept),
        "auto" => Ok(Turn::Auto),
        "mitre_first" => Ok(Turn::MitreFirst),
        _ => Err(value_error(
            "turn must be 'mitre', 'swept', 'auto' or 'mitre_first'",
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

/// Edit a tagged copy of `body` in place with `edit` and read the result's history when asked.
fn edited(
    py: Python<'_>,
    body: &Body,
    tracked: bool,
    operation: &'static str,
    edit: impl FnOnce(&solidcore_ops::Body, &solidcore_ops::Order) -> KResult<()> + Send,
) -> PyResult<Py<PyAny>> {
    let (out, rec) = detach(py, || {
        let op = operand(body, 0, tracked, operation)?;
        edit(&op.body, &op.order)?;
        let rec = if tracked {
            Some(history::read(
                &op.body,
                std::slice::from_ref(&op.topo),
                operation,
            )?)
        } else {
            None
        };
        Ok((Body::from_ops(op.body), rec))
    })?;
    returned(py, Some(out), rec)
}

/// `body` with `edges` blended: `sizes` is one size for every edge or one per edge. `kind`:
/// `"round"` (rolling ball), `"curvature"` (G2 round), `"chord"` (round sized by its chord
/// width) or `"chamfer"` (equal distances). `turn` says how two rounds meeting at a sharp side
/// edge on a shared face turn (`"mitre"`, `"swept"`, `"auto"`, `"mitre_first"`);
/// `chamfer_corner` how chamfers close a corner where every edge is chamfered (`"mitre"` or
/// `"facet"`); `setbacks` sets rounds back from corner vertices (`(vertex, distance)` pairs).
#[pyfunction]
#[pyo3(signature = (body, edges, sizes, *, kind = "round", turn = "mitre", chamfer_corner = "mitre", setbacks = None, proved = false, history = false))]
#[allow(clippy::too_many_arguments)]
fn blend(
    py: Python<'_>,
    body: &Bound<'_, Body>,
    edges: Vec<Bound<'_, PyAny>>,
    sizes: Bound<'_, PyAny>,
    kind: &str,
    turn: &str,
    chamfer_corner: &str,
    setbacks: Option<Vec<(Bound<'_, PyAny>, f64)>>,
    proved: bool,
    history: bool,
) -> PyResult<Py<PyAny>> {
    let kind = kind_of(kind)?;
    let options = BlendOptions {
        turn: turn_of(turn)?,
        chamfer_corner: match chamfer_corner {
            "mitre" => ChamferCorner::Mitre,
            "facet" => ChamferCorner::Facet,
            _ => return Err(value_error("chamfer_corner must be 'mitre' or 'facet'")),
        },
        contract: contract_of(proved),
        judge: None,
    };
    let picked = view_indices(body, &edges, "blend")?;
    if picked.len() != edges.len() {
        return Err(value_error("blend: an edge is given twice"));
    }
    let sizes: Vec<f64> = match sizes.extract::<f64>() {
        Ok(s) => vec![s],
        Err(_) => sizes.extract()?,
    };
    let backs = setbacks
        .unwrap_or_default()
        .iter()
        .map(|(v, d)| {
            Ok(SetBack {
                vertex: view_index(body, v, "blend")?,
                distance: *d,
            })
        })
        .collect::<PyResult<Vec<_>>>()?;
    edited(py, body.get(), history, "blend", |b, order| {
        blend_ordered(
            b,
            order,
            kind,
            &picked,
            &sizes,
            &backs,
            Corners::Filled,
            options,
        )
        .kernel("blend")
        .map(|_| ())
    })
}

/// `body` with `edges` chamfered `distance` back along `faces[i]` (one of edge i's two faces)
/// and, on the other face, `distance2` back or at `angle` (radians, to the first face).
#[pyfunction]
#[pyo3(signature = (body, edges, faces, distance, *, distance2 = None, angle = None, proved = false, history = false))]
#[allow(clippy::too_many_arguments)]
fn chamfer_sides(
    py: Python<'_>,
    body: &Bound<'_, Body>,
    edges: Vec<Bound<'_, PyAny>>,
    faces: Vec<Bound<'_, PyAny>>,
    distance: f64,
    distance2: Option<f64>,
    angle: Option<f64>,
    proved: bool,
    history: bool,
) -> PyResult<Py<PyAny>> {
    let second = match (distance2, angle) {
        (Some(d), None) => ChamferSecond::Distance(d),
        (None, Some(a)) => ChamferSecond::Angle(a),
        (None, None) => ChamferSecond::Distance(distance),
        _ => return Err(value_error("chamfer_sides: distance2 or angle, not both")),
    };
    if faces.len() != edges.len() {
        return Err(value_error("chamfer_sides: one face per edge"));
    }
    let picked = edges
        .iter()
        .map(|e| view_index(body, e, "chamfer_sides"))
        .collect::<PyResult<Vec<_>>>()?;
    let along = faces
        .iter()
        .map(|f| view_index(body, f, "chamfer_sides"))
        .collect::<PyResult<Vec<_>>>()?;
    edited(py, body.get(), history, "chamfer_sides", |b, order| {
        chamfer_sides_ordered_with(
            b,
            order,
            &picked,
            &along,
            distance,
            second,
            contract_of(proved),
        )
        .kernel("chamfer_sides")
    })
}

/// A clamped uniform knot vector on [0, 1] for `count` control values of `degree`.
fn clamped_uniform(count: usize, degree: usize) -> Vec<f64> {
    let inner = count.saturating_sub(degree + 1);
    let mut k = vec![0.0; degree + 1];
    k.extend((1..=inner).map(|i| i as f64 / (inner + 1) as f64));
    k.extend(vec![1.0; degree + 1]);
    k
}

/// `body` with `edge` rounded at a radius that varies along it: the B-spline law of `degree`
/// through the control `radii` (from the edge's end nearest `start` to its other end; `knots`
/// clamped on [0, 1], uniform when not given). Two radii and degree 1 run linearly from one to
/// the other.
#[pyfunction]
#[pyo3(signature = (body, edge, start, radii, *, degree = 1, knots = None, proved = false, history = false))]
#[allow(clippy::too_many_arguments)]
fn fillet_variable(
    py: Python<'_>,
    body: &Bound<'_, Body>,
    edge: Bound<'_, PyAny>,
    start: [f64; 3],
    radii: Vec<f64>,
    degree: usize,
    knots: Option<Vec<f64>>,
    proved: bool,
    history: bool,
) -> PyResult<Py<PyAny>> {
    let e = view_index(body, &edge, "fillet_variable")?;
    let knots = knots.unwrap_or_else(|| clamped_uniform(radii.len(), degree));
    edited(py, body.get(), history, "fillet_variable", |b, order| {
        fillet_variable_ordered_with(
            b,
            order,
            e,
            start,
            degree,
            &knots,
            &radii,
            contract_of(proved),
        )
        .kernel("fillet_variable")
    })
}

/// The largest size up to `size` (on a grid of three significant digits) at which `edges` of
/// `body` blend by `kind`, searched by building candidates (at most `budget`): `(size, body)`,
/// or `None` when no candidate built.
#[pyfunction]
#[pyo3(signature = (body, edges, size, *, kind = "round", budget = FIT_CANDIDATES))]
fn largest_blend(
    py: Python<'_>,
    body: &Bound<'_, Body>,
    edges: Vec<Bound<'_, PyAny>>,
    size: f64,
    kind: &str,
    budget: usize,
) -> PyResult<Option<(f64, Body)>> {
    let kind = kind_of(kind)?;
    let picked = view_indices(body, &edges, "largest_blend")?;
    if picked.is_empty() {
        return Err(argument("largest_blend").into_py(py));
    }
    let body = body.get();
    detach(py, || {
        let r = body.resolved()?;
        let topo = r.topo()?;
        let attempt = |s: f64| -> Result<solidcore_ops::Body, Error> {
            let (copy, order) = r.body.copy_with_order(&topo.order)?;
            blend_ordered(
                &copy,
                &order,
                kind,
                &picked,
                &[s],
                &[],
                Corners::Filled,
                BlendOptions::default(),
            )?;
            Ok(copy)
        };
        let how = |e: &Error| match e {
            Error::TooLarge { size, .. } => FitRefusal::TooLarge { named: Some(*size) },
            Error::NoRoom => FitRefusal::TooLarge { named: None },
            Error::Argument | Error::Internal(_) | Error::Cancelled => FitRefusal::Stop,
            _ => FitRefusal::Failed,
        };
        let found = largest_that_fits(size, None, budget, attempt, how)
            .map_err(|e| failure("largest_blend", e))?;
        Ok(found.found.map(|(s, b)| (s, Body::from_ops(b))))
    })
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(blend, m)?)?;
    m.add_function(wrap_pyfunction!(chamfer_sides, m)?)?;
    m.add_function(wrap_pyfunction!(fillet_variable, m)?)?;
    m.add_function(wrap_pyfunction!(largest_blend, m)?)?;
    Ok(())
}
