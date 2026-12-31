#![allow(clippy::needless_update)]

mod appender;
mod block;
mod block_cache;
mod block_compressor;
mod bytes;
mod directory;
mod error;
mod file_lock;
mod frame;
mod header;
mod metadata_block;
mod options;
#[cfg(feature = "python")]
mod python;
mod reader;
mod repair;
mod row_block;
mod row_writer;
mod shuffle;
mod tokenizer;
mod training;
mod writer;

pub use appender::{Appender, append_tokn};
pub use block::{Block, Row};
pub use error::{Error, Result};
pub use options::{
    AppendToknOptions, DEFAULT_BLOCK_SIZE_LIMIT, DEFAULT_CACHED_BLOCK_COUNT,
    DEFAULT_COMPRESSION_LEVEL, ParseToknOptions, RepairToknOptions, WriteToknOptions,
};
pub use reader::{Reader, parse_tokn};
pub use repair::repair_tokn;
pub use tokenizer::{
    DEFAULT_TOKEN_COUNT, MAX_TOKEN_COUNT, Tokenizer, TokenizerError, TrainTokenizerOptions,
};
pub use training::{
    Batch, DEFAULT_MEMORY_BUDGET, ReadTrainingOptions, TrainingReader, TrainingRow, read_training,
};
pub use writer::{Writer, write_tokn};
