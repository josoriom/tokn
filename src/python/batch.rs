use pyo3::exceptions::PyIndexError;
use pyo3::prelude::*;
use pyo3::types::PySlice;

use crate::python::arrays::{BoundArray, TokenArray, make_bound_array, make_token_array};

#[pyclass(name = "Batch", module = "tokn", frozen)]
pub(super) struct PythonBatch {
    #[pyo3(get)]
    tokens: Py<TokenArray>,
    #[pyo3(get)]
    bounds: Py<BoundArray>,
    row_bounds: Vec<usize>,
}

impl PythonBatch {
    pub(super) fn new(py: Python<'_>, tokens: Vec<u16>, row_bounds: Vec<usize>) -> Self {
        Self {
            tokens: make_token_array(py, tokens).unbind(),
            bounds: make_bound_array(py, &row_bounds).unbind(),
            row_bounds,
        }
    }

    fn get_tokens_between<'py>(
        &self,
        py: Python<'py>,
        row_index: usize,
        first_bound: usize,
    ) -> PyResult<Bound<'py, PyAny>> {
        if row_index >= self.row_count() {
            let message = format!("row {row_index} is not in the batch");
            return Err(PyIndexError::new_err(message));
        }
        let bound = row_index * 2 + first_bound;
        let start = self.row_bounds[bound] as isize;
        let end = self.row_bounds[bound + 1] as isize;
        self.tokens
            .bind(py)
            .get_item(PySlice::new(py, start, end, 1))
    }
}

#[pymethods]
impl PythonBatch {
    #[getter]
    fn row_count(&self) -> usize {
        self.row_bounds.len() / 2
    }

    #[getter]
    fn token_count(&self) -> usize {
        self.row_bounds.last().copied().unwrap_or(0)
    }

    fn __len__(&self) -> usize {
        self.row_count()
    }

    fn get_input<'py>(&self, py: Python<'py>, row_index: usize) -> PyResult<Bound<'py, PyAny>> {
        self.get_tokens_between(py, row_index, 0)
    }

    fn get_output<'py>(&self, py: Python<'py>, row_index: usize) -> PyResult<Bound<'py, PyAny>> {
        self.get_tokens_between(py, row_index, 1)
    }
}
