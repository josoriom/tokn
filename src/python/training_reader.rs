use std::path::PathBuf;

use pyo3::prelude::*;

use crate::python::batch::PythonBatch;
use crate::python::batch_iterator::PythonBatchIterator;
use crate::python::tokenizer::PythonTokenizer;
use crate::training::{
    DEFAULT_MEMORY_BUDGET, ReadTrainingOptions, TrainingReader, check_batch_row_count,
    read_training,
};

#[pyclass(name = "TrainingReader", module = "tokn")]
pub(super) struct PythonTrainingReader {
    training_reader: TrainingReader,
}

fn get_training_options(
    memory_budget: usize,
    thread_count: Option<usize>,
    shuffle_seed: Option<u64>,
) -> ReadTrainingOptions {
    let default_options = ReadTrainingOptions::default();
    ReadTrainingOptions {
        memory_budget,
        thread_count: thread_count.unwrap_or(default_options.thread_count),
        shuffle_seed,
        ..default_options
    }
}

#[pyfunction(name = "read_training")]
#[pyo3(signature = (path, *, memory_budget=DEFAULT_MEMORY_BUDGET, thread_count=None, shuffle_seed=None))]
pub(super) fn read_training_for_python(
    py: Python<'_>,
    path: PathBuf,
    memory_budget: usize,
    thread_count: Option<usize>,
    shuffle_seed: Option<u64>,
) -> PyResult<PythonTrainingReader> {
    let options = get_training_options(memory_budget, thread_count, shuffle_seed);
    let training_reader = py.detach(|| read_training(path, options))?;
    Ok(PythonTrainingReader { training_reader })
}

#[pymethods]
impl PythonTrainingReader {
    #[getter]
    fn row_count(&self) -> u64 {
        self.training_reader.row_count()
    }

    #[getter]
    fn epoch(&self) -> u64 {
        self.training_reader.epoch()
    }

    #[getter]
    fn memory_budget(&self) -> usize {
        self.training_reader.memory_budget()
    }

    #[getter]
    fn memory_in_use(&self) -> usize {
        self.training_reader.memory_in_use()
    }

    #[getter]
    fn peak_memory_in_use(&self) -> usize {
        self.training_reader.peak_memory_in_use()
    }

    pub(super) fn next_batch(
        &mut self,
        py: Python<'_>,
        row_count: usize,
    ) -> PyResult<Option<PythonBatch>> {
        let batch = py.detach(|| self.training_reader.next_batch(row_count))?;
        Ok(batch.map(|batch| {
            let (tokens, bounds) = batch.into_tokens_and_bounds();
            PythonBatch::new(py, tokens, bounds)
        }))
    }

    fn start_next_epoch(&mut self, py: Python<'_>) -> PyResult<()> {
        Ok(py.detach(|| self.training_reader.start_next_epoch())?)
    }

    fn batches(reader: Py<Self>, row_count: usize) -> PyResult<PythonBatchIterator> {
        check_batch_row_count(row_count)?;
        Ok(PythonBatchIterator::new(reader, row_count))
    }

    fn get_tokenizer(&self) -> PyResult<PythonTokenizer> {
        PythonTokenizer::from_bytes(self.training_reader.get_tokenizer())
    }
}
