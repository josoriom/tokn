use std::io::ErrorKind;

use pyo3::PyErr;
use pyo3::exceptions::{PyFileNotFoundError, PyIndexError, PyOSError, PyValueError};

use crate::error::Error;
use crate::tokenizer::TokenizerError;

impl From<Error> for PyErr {
    fn from(error: Error) -> Self {
        let message = error.to_string();
        match error {
            Error::Io(io_error) if io_error.kind() == ErrorKind::NotFound => {
                PyFileNotFoundError::new_err(message)
            }
            Error::Io(_) | Error::FileInUse => PyOSError::new_err(message),
            Error::RowOutOfRange(_) | Error::BlockOutOfRange(_) => PyIndexError::new_err(message),
            _ => PyValueError::new_err(message),
        }
    }
}

impl From<TokenizerError> for PyErr {
    fn from(error: TokenizerError) -> Self {
        PyValueError::new_err(error.to_string())
    }
}
