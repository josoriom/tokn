use std::path::PathBuf;

use pyo3::prelude::*;

use crate::options::{DEFAULT_CACHED_BLOCK_COUNT, ParseToknOptions};
use crate::python::arrays::{TokenArray, make_token_array};
use crate::python::batch::PythonBatch;
use crate::python::tokenizer::PythonTokenizer;
use crate::reader::{Reader, parse_tokn};

type InputAndOutput<'py> = (Bound<'py, TokenArray>, Bound<'py, TokenArray>);

#[pyclass(name = "Reader", module = "tokn", frozen)]
pub(super) struct PythonReader {
    reader: Reader,
}

#[pyfunction(name = "parse_tokn")]
#[pyo3(signature = (path, *, cached_block_count=DEFAULT_CACHED_BLOCK_COUNT))]
pub(super) fn parse_tokn_for_python(
    py: Python<'_>,
    path: PathBuf,
    cached_block_count: usize,
) -> PyResult<PythonReader> {
    let options = ParseToknOptions {
        cached_block_count,
        ..Default::default()
    };
    let reader = py.detach(|| parse_tokn(path, options))?;
    Ok(PythonReader { reader })
}

#[pymethods]
impl PythonReader {
    #[getter]
    fn row_count(&self) -> u64 {
        self.reader.row_count()
    }

    #[getter]
    fn block_count(&self) -> usize {
        self.reader.block_count()
    }

    fn get_input_length(&self, row_index: u64) -> PyResult<usize> {
        Ok(self.reader.get_input_length(row_index)?)
    }

    fn get_output_length(&self, row_index: u64) -> PyResult<usize> {
        Ok(self.reader.get_output_length(row_index)?)
    }

    fn read_row<'py>(&self, py: Python<'py>, row_index: u64) -> PyResult<InputAndOutput<'py>> {
        let row = py.detach(|| self.reader.read_row(row_index))?;
        let input = make_token_array(py, row.input);
        let output = make_token_array(py, row.output);
        Ok((input, output))
    }

    fn read_block(&self, py: Python<'_>, block_index: usize) -> PyResult<PythonBatch> {
        let block = py.detach(|| self.reader.read_block(block_index))?;
        let (tokens, bounds) = block.into_tokens_and_bounds();
        Ok(PythonBatch::new(py, tokens, bounds))
    }

    fn read_metadata(&self, py: Python<'_>, row_index: u64) -> PyResult<Option<String>> {
        Ok(py.detach(|| self.reader.read_metadata(row_index))?)
    }

    fn get_tokenizer(&self) -> PyResult<PythonTokenizer> {
        PythonTokenizer::from_bytes(self.reader.get_tokenizer())
    }
}
