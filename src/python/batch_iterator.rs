use pyo3::prelude::*;

use crate::python::batch::PythonBatch;
use crate::python::training_reader::PythonTrainingReader;

#[pyclass(name = "BatchIterator", module = "tokn", frozen)]
pub(super) struct PythonBatchIterator {
    reader: Py<PythonTrainingReader>,
    row_count: usize,
}

impl PythonBatchIterator {
    pub(super) fn new(reader: Py<PythonTrainingReader>, row_count: usize) -> Self {
        Self { reader, row_count }
    }
}

#[pymethods]
impl PythonBatchIterator {
    fn __iter__(iterator: Py<Self>) -> Py<Self> {
        iterator
    }

    fn __next__(&self, py: Python<'_>) -> PyResult<Option<PythonBatch>> {
        let mut reader = self.reader.bind(py).try_borrow_mut()?;
        reader.next_batch(py, self.row_count)
    }
}
