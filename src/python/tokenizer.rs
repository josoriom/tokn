use numpy::PyReadonlyArray1;
use pyo3::prelude::*;

use crate::python::arrays::{TokenArray, make_token_array};
use crate::tokenizer::Tokenizer;

#[derive(FromPyObject)]
pub(super) enum TokenIds<'py> {
    Array(PyReadonlyArray1<'py, u16>),
    List(Vec<u16>),
}

#[pyclass(name = "Tokenizer", module = "tokn", frozen)]
pub(super) struct PythonTokenizer {
    tokenizer: Tokenizer,
}

impl PythonTokenizer {
    pub(super) fn from_bytes(tokenizer_bytes: &[u8]) -> PyResult<Self> {
        let tokenizer = Tokenizer::from_bytes(tokenizer_bytes)?;
        Ok(Self { tokenizer })
    }
}

#[pymethods]
impl PythonTokenizer {
    #[getter]
    fn token_count(&self) -> usize {
        self.tokenizer.token_count()
    }

    fn encode<'py>(&self, py: Python<'py>, text: &str) -> Bound<'py, TokenArray> {
        make_token_array(py, self.tokenizer.encode(text))
    }

    fn encode_plain<'py>(&self, py: Python<'py>, text: &str) -> Bound<'py, TokenArray> {
        make_token_array(py, self.tokenizer.encode_plain(text))
    }

    fn decode(&self, token_ids: TokenIds<'_>) -> PyResult<String> {
        let text = match &token_ids {
            TokenIds::Array(array) => self.tokenizer.decode(array.as_slice()?)?,
            TokenIds::List(list) => self.tokenizer.decode(list)?,
        };
        Ok(text)
    }
}
