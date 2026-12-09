// Parts of this file are derived from solidfunc (https://github.com/DavidMStraub/solidfunc),
// Copyright (c) 2026 David Straub, MIT License (see licenses/solidfunc-LICENSE).

//! STEP exchange through `solidcore-step`: bodies written as one part, and the solids and
//! sheets of a file read back with their placements in the file's assembly.

use std::collections::BTreeMap;
use std::sync::Arc;

use pyo3::prelude::*;
use solidcore_ops::{placed_bodies, Error};
use solidcore_record::step::product;
use solidcore_step::write::product::{bodies, ExportBody, Header};
use solidcore_step::{p21, topology};

use crate::body::{Body, Resolved, Topo};
use crate::errors::{detach, failure, KResult, Kernel};
use crate::place;

fn step_error(operation: &str, why: String) -> crate::errors::Failure {
    failure(operation, Error::Record(why))
}

/// STEP (AP242) text holding `bodies`, each `(name, body)`, as one part.
#[pyfunction]
#[pyo3(signature = (named, *, file_name = "model.step", system = "solidcore_py"))]
fn export_step(
    py: Python<'_>,
    named: Vec<(String, PyRef<'_, Body>)>,
    file_name: &str,
    system: &str,
) -> PyResult<String> {
    let items: Vec<(String, &Body)> = named.iter().map(|(n, b)| (n.clone(), &**b)).collect();
    detach(py, || {
        let topos: Vec<Arc<Topo>> = items
            .iter()
            .map(|(_, b)| b.topo())
            .collect::<KResult<_>>()?;
        let list = items
            .iter()
            .zip(&topos)
            .map(|((name, _), topo)| ExportBody {
                name: name.clone(),
                record: &topo.record,
                color: None,
                faces: Vec::new(),
                layer: String::new(),
            })
            .collect();
        let header = Header {
            file_name: file_name.to_owned(),
            originating_system: system.to_owned(),
            preprocessor_version: format!("solidcore_py {}", env!("CARGO_PKG_VERSION")),
            ..Header::default()
        };
        bodies(list, &header).map_err(|e| step_error("export_step", format!("{e:?}")))
    })
}

/// The solids and sheets of STEP `text`, each `(name, body)`, placed where the file's assembly
/// puts them (each placement pending on its body, applied when first needed).
#[pyfunction]
fn import_step(py: Python<'_>, text: &str) -> PyResult<Vec<(String, Body)>> {
    let read = detach(py, || {
        let exchange = p21::parse(text).map_err(|e| step_error("import_step", e.to_string()))?;
        let read = topology::read_solids(&exchange);
        if let Some(f) = read.failures.first() {
            return Err(step_error(
                "import_step",
                format!("STEP entity #{}: {}", f.item, f.message),
            ));
        }
        let structure =
            product::read(&exchange).map_err(|e| step_error("import_step", e.to_string()))?;
        let placements = placed_bodies(&structure).map_err(|e| step_error("import_step", e))?;
        let mut out = Vec::new();
        let mut by_item = BTreeMap::new();
        for solid in read.solids {
            let (body, _) =
                solidcore_ops::Body::from_record(&solid.brep, false).kernel("import_step")?;
            by_item.insert(solid.item, (solid.name, Resolved::new(body)));
        }
        if placements.is_empty() {
            for (_, (name, body)) in by_item {
                out.push((name, body, None));
            }
        } else {
            for p in placements {
                let (name, body) = by_item
                    .get(&p.entity)
                    .ok_or_else(|| step_error("import_step", format!("no body #{}", p.entity)))?;
                out.push((name.clone(), Arc::clone(body), Some(p.transform)));
            }
        }
        Ok(out)
    })?;
    read.into_iter()
        .map(|(name, body, transform)| {
            let body = Body::from_resolved(body);
            let body = match transform {
                Some(m) if !place::is_identity(&m) => body.moved(py, place::to_python(&m))?,
                _ => body,
            };
            Ok((name, body))
        })
        .collect()
}

pub(crate) fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(export_step, m)?)?;
    m.add_function(wrap_pyfunction!(import_step, m)?)
}
