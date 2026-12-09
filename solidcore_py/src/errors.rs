//! Kernel failures as Python exceptions that carry their data.
//!
//! Every failure of a kernel call is raised as a subclass of `KernelError`, chosen by what a
//! caller can do about it, with the kernel's own description attached as attributes: the
//! failing operation's variant name (`kind`), the kernel's stable error code and routine, its
//! class, the remedy and, where the kernel computed one, the size that would build (`fit`).

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use solidcore_failure::{Bound as FitBound, InputChange};
use solidcore_ops::error::Remedy;
use solidcore_ops::{Error, FailureCode};

/// The Python class a failure is raised as.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Family {
    Argument,
    Refusal,
    Gap,
    Defect,
    Empty,
    Other,
}

/// A kernel failure, with the code the session recorded for it (when the call was the kernel's).
#[derive(Debug, Clone)]
pub(crate) struct Failure {
    pub operation: String,
    pub error: Error,
    pub code: Option<FailureCode>,
}

/// The result of work run with the interpreter released.
pub(crate) type KResult<T> = std::result::Result<T, Failure>;

/// Attach `operation`'s name and the failure code recorded on this thread to `error`.
/// Call on the thread that ran the kernel call (inside `Python::detach`).
pub(crate) fn failure(operation: &str, error: Error) -> Failure {
    Failure {
        operation: operation.to_owned(),
        error,
        code: solidcore_ops::session::take_failure_code(),
    }
}

/// Map an ops result into a [`KResult`], recording the failure's code.
pub(crate) trait Kernel<T> {
    fn kernel(self, operation: &str) -> KResult<T>;
}

impl<T> Kernel<T> for solidcore_ops::Result<T> {
    fn kernel(self, operation: &str) -> KResult<T> {
        self.map_err(|e| failure(operation, e))
    }
}

/// Drop any failure code an earlier call on this thread left behind, so the next one read is
/// this call's.
pub(crate) fn clear_codes() {
    let _ = solidcore_ops::session::take_failure_code();
    let _ = solidcore_ops::session::take_failure_detail();
}

/// A failure this binding raises itself for a request the kernel has no operation for.
pub(crate) fn gap(operation: &str, what: &'static str) -> Failure {
    Failure {
        operation: operation.to_owned(),
        error: Error::Unsupported(what),
        code: None,
    }
}

/// A failure of an argument this binding checks itself.
pub(crate) fn argument(operation: &str) -> Failure {
    Failure {
        operation: operation.to_owned(),
        error: Error::Argument,
        code: None,
    }
}

/// A failure the binding raises for data the kernel gave back that it cannot read.
pub(crate) fn record(operation: &str, why: String) -> Failure {
    Failure {
        operation: operation.to_owned(),
        error: Error::Record(why),
        code: None,
    }
}

fn family(error: &Error) -> Family {
    match error {
        Error::Argument => return Family::Argument,
        Error::Empty => return Family::Empty,
        Error::Unsupported(_) | Error::Unported(_) => return Family::Gap,
        Error::Internal(_) | Error::EmptyRefuted { .. } => return Family::Defect,
        _ => {}
    }
    match error.remedy() {
        Some(Remedy::Unsupported) => Family::Gap,
        Some(Remedy::Report) => Family::Defect,
        Some(Remedy::Resize { .. } | Remedy::ChangeInput { .. }) => Family::Refusal,
        _ => match error {
            Error::Refused { .. }
            | Error::NoRoom
            | Error::NotSolid
            | Error::NotSolidBecause { .. }
            | Error::Degenerate
            | Error::Declined { .. }
            | Error::EdgeNotBlendable { .. }
            | Error::NoEffect
            | Error::CurveDoesNotCut
            | Error::ToolStopsShort
            | Error::FacesCloseAtBothEnds
            | Error::FaceClosesToPoint { .. }
            | Error::Profile(..) => Family::Refusal,
            _ => Family::Other,
        },
    }
}

fn remedy_name(remedy: &Remedy) -> &'static str {
    match remedy {
        Remedy::Resize { .. } => "resize",
        Remedy::ChangeInput { .. } => "change_input",
        Remedy::Unsupported => "unsupported",
        Remedy::MoreFuel => "more_fuel",
        Remedy::Report => "report",
        _ => "other",
    }
}

fn bound_name(bound: FitBound) -> &'static str {
    match bound {
        FitBound::AtMost => "at_most",
        FitBound::AtLeast => "at_least",
    }
}

impl Failure {
    /// The Python exception for this failure.
    pub(crate) fn into_py(self, py: Python<'_>) -> PyErr {
        let message = format!("{}: {}", self.operation, self.error);
        let class = match family(&self.error) {
            Family::Argument => "KernelArgumentError",
            Family::Refusal => "KernelRefusalError",
            Family::Gap => "KernelGapError",
            Family::Defect => "KernelDefectError",
            Family::Empty => "EmptyResultError",
            Family::Other => "KernelError",
        };
        match self.build(py, class, message) {
            Ok(err) | Err(err) => err,
        }
    }

    fn build(&self, py: Python<'_>, class: &str, message: String) -> PyResult<PyErr> {
        let err = PyErr::from_value(error_class(py, class)?.call1((message,))?);
        self.annotate(py, &err)?;
        Ok(err)
    }

    fn annotate(&self, py: Python<'_>, err: &PyErr) -> PyResult<()> {
        let value = err.value(py);
        value.setattr("operation", self.operation.as_str())?;
        value.setattr("kind", self.error.name())?;
        value.setattr("detail", self.error.to_string())?;
        let (code, routine, class) = match &self.code {
            Some(code) => (
                Some(code.kind),
                Some(code.operation),
                Some(code.class.name()),
            ),
            None => (None, None, None),
        };
        value.setattr("code", code)?;
        value.setattr("routine", routine)?;
        value.setattr("error_class", class)?;
        let remedy = self.error.remedy();
        value.setattr("remedy", remedy.as_ref().map(remedy_name))?;
        let fit = match remedy {
            Some(Remedy::Resize { fit: Some(fit) }) => {
                let d = PyDict::new(py);
                d.set_item("size", fit.size)?;
                d.set_item("measure", fit.measure.name())?;
                d.set_item("bound", bound_name(fit.bound))?;
                d.set_item("inclusive", fit.inclusive)?;
                d.set_item("edge", fit.edge)?;
                Some(d)
            }
            _ => None,
        };
        value.setattr("fit", fit)?;
        let change = match remedy {
            Some(Remedy::ChangeInput { what }) => Some(match what {
                InputChange::AlsoBlend { edge } => {
                    format!(
                        "also_blend{}",
                        edge.map_or(String::new(), |e| format!(":{e}"))
                    )
                }
                InputChange::PlanarSplitEndSupport => "planar_split_end_support".to_owned(),
                InputChange::RegularSideEdge => "regular_side_edge".to_owned(),
                _ => "other".to_owned(),
            }),
            _ => None,
        };
        value.setattr("change", change)?;
        let edge = match &self.error {
            Error::EdgeNotBlendable { edge, .. } | Error::ContinuesInto { edge, .. } => Some(*edge),
            _ => None,
        };
        value.setattr("edge", edge)?;
        Ok(())
    }
}

/// Run `f` with the interpreter released, turning a failure into its Python exception.
pub(crate) fn detach<T: Send>(
    py: Python<'_>,
    f: impl FnOnce() -> KResult<T> + Send,
) -> PyResult<T> {
    py.detach(|| {
        clear_codes();
        f()
    })
    .map_err(|e| e.into_py(py))
}

/// A `ValueError` for an argument the binding checks before any kernel call.
pub(crate) fn value_error(message: impl Into<String>) -> PyErr {
    PyValueError::new_err(message.into())
}

/// The exception class `name` of the package's error module.
pub(crate) fn error_class<'py>(py: Python<'py>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    py.import("solidcore_py._errors")?.getattr(name)
}
