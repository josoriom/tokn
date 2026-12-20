mod arrays;
mod batch;
mod batch_iterator;
mod errors;
mod reader;
mod tokenizer;
mod training_reader;

use pyo3::prelude::*;

use crate::options::DEFAULT_CACHED_BLOCK_COUNT;
use crate::training::DEFAULT_MEMORY_BUDGET;

#[pymodule(name = "tokn")]
fn add_python_classes(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(reader::parse_tokn_for_python, module)?)?;
    module.add_function(wrap_pyfunction!(
        training_reader::read_training_for_python,
        module
    )?)?;
    module.add_class::<reader::PythonReader>()?;
    module.add_class::<training_reader::PythonTrainingReader>()?;
    module.add_class::<batch::PythonBatch>()?;
    module.add_class::<batch_iterator::PythonBatchIterator>()?;
    module.add_class::<tokenizer::PythonTokenizer>()?;
    module.add("DEFAULT_CACHED_BLOCK_COUNT", DEFAULT_CACHED_BLOCK_COUNT)?;
    module.add("DEFAULT_MEMORY_BUDGET", DEFAULT_MEMORY_BUDGET)
}
