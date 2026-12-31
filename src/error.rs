use std::fmt;

use crate::tokenizer::TokenizerError;

pub type Result<T> = std::result::Result<T, Error>;

#[derive(Debug)]
#[non_exhaustive]
pub enum Error {
    Io(std::io::Error),
    NotATokenFile,
    UnsupportedVersion(u16),
    UnsupportedElementWidth(u8),
    UnsupportedCodec(u8),
    Incomplete,
    ChecksumMismatch,
    Damaged(String),
    RowOutOfRange(u64),
    BlockOutOfRange(usize),
    RowTooLong,
    InvalidTokenizer(TokenizerError),
    TokenizerChangesOldTokens,
    UnknownTokenId(u16),
    InvalidOption(String),
    Compress(String),
    Decompress(String),
    FileInUse,
}

impl Error {
    pub(crate) fn damaged(reason: &str) -> Self {
        Error::Damaged(reason.to_owned())
    }

    pub(crate) fn invalid_option(reason: &str) -> Self {
        Error::InvalidOption(reason.to_owned())
    }

    pub(crate) fn compress(error: cosmoz::EncodeError) -> Self {
        Error::Compress(error.to_string())
    }

    pub(crate) fn decompress(error: cosmoz::DecodeError) -> Self {
        Error::Decompress(error.to_string())
    }
}

impl fmt::Display for Error {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Error::Io(error) => write!(formatter, "file error: {error}"),
            Error::NotATokenFile => formatter.write_str("this is not a tokn file"),
            Error::UnsupportedVersion(version) => {
                write!(formatter, "format version {version} is not supported")
            }
            Error::UnsupportedElementWidth(width) => {
                write!(formatter, "element width {width} is not supported")
            }
            Error::UnsupportedCodec(codec) => write!(formatter, "codec {codec} is not supported"),
            Error::Incomplete => {
                formatter.write_str("the file has no valid directory, run repair_tokn on it")
            }
            Error::ChecksumMismatch => {
                formatter.write_str("the stored bytes do not match their checksum")
            }
            Error::Damaged(reason) => write!(formatter, "the file is damaged: {reason}"),
            Error::RowOutOfRange(row) => write!(formatter, "row {row} does not exist"),
            Error::BlockOutOfRange(block) => write!(formatter, "block {block} does not exist"),
            Error::RowTooLong => formatter.write_str("a row is too long for one block"),
            Error::InvalidTokenizer(error) => write!(formatter, "{error}"),
            Error::TokenizerChangesOldTokens => formatter.write_str(
                "the new tokenizer changes or drops a token or a merge rule that is in the file",
            ),
            Error::UnknownTokenId(id) => {
                write!(
                    formatter,
                    "token id {id} is not in the tokenizer of the file"
                )
            }
            Error::InvalidOption(reason) => write!(formatter, "an option is not valid: {reason}"),
            Error::Compress(reason) => write!(formatter, "compression failed: {reason}"),
            Error::Decompress(reason) => write!(formatter, "decompression failed: {reason}"),
            Error::FileInUse => {
                formatter.write_str("the file is in use by another reader or writer")
            }
        }
    }
}

impl std::error::Error for Error {}

impl From<std::io::Error> for Error {
    fn from(error: std::io::Error) -> Self {
        Error::Io(error)
    }
}

impl From<TokenizerError> for Error {
    fn from(error: TokenizerError) -> Self {
        match error {
            TokenizerError::InvalidOption(reason) => Error::InvalidOption(reason),
            other => Error::InvalidTokenizer(other),
        }
    }
}
