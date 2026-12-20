use std::fmt;

use super::{MAX_TOKEN_COUNT, MAX_TOKEN_LENGTH};

#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub enum TokenizerError {
    TooManyTokens,
    EmptyToken,
    TokenTooLong,
    TokenIsNotSpecial,
    UnknownTokenId(u16),
    InvalidText,
    InvalidBytes(String),
    InvalidOption(String),
}

impl TokenizerError {
    pub(super) fn invalid_bytes(reason: &str) -> Self {
        Self::InvalidBytes(reason.to_owned())
    }
}

impl fmt::Display for TokenizerError {
    fn fmt(&self, output: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::TooManyTokens => write!(
                output,
                "the tokenizer cannot hold more than {MAX_TOKEN_COUNT} tokens"
            ),
            Self::EmptyToken => write!(output, "a token cannot be empty"),
            Self::TokenTooLong => write!(
                output,
                "a token cannot be longer than {MAX_TOKEN_LENGTH} bytes"
            ),
            Self::TokenIsNotSpecial => write!(
                output,
                "the token already exists and it is not a special token"
            ),
            Self::UnknownTokenId(id) => write!(output, "the token id {id} is not in the tokenizer"),
            Self::InvalidText => write!(output, "the token ids do not decode to valid UTF-8 text"),
            Self::InvalidBytes(reason) => {
                write!(output, "the tokenizer bytes are not valid: {reason}")
            }
            Self::InvalidOption(reason) => write!(output, "an option is not valid: {reason}"),
        }
    }
}

impl std::error::Error for TokenizerError {}
