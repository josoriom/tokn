use numpy::{IntoPyArray, PyArray1};
use pyo3::prelude::*;

pub(super) type TokenArray = PyArray1<u16>;
pub(super) type BoundArray = PyArray1<i64>;

pub(super) fn make_token_array(py: Python<'_>, tokens: Vec<u16>) -> Bound<'_, TokenArray> {
    tokens.into_pyarray(py)
}

pub(super) fn make_bound_array<'py>(py: Python<'py>, bounds: &[usize]) -> Bound<'py, BoundArray> {
    let bounds: Vec<i64> = bounds.iter().map(|&bound| bound as i64).collect();
    bounds.into_pyarray(py)
}
