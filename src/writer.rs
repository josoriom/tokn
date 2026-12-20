use std::fmt;
use std::fs::File;
use std::io::Write;
use std::path::Path;

use crate::directory::Directory;
use crate::error::Result;
use crate::header::{HEADER_SIZE, Header};
use crate::options::WriteToknOptions;
use crate::row_writer::RowWriter;
use crate::tokenizer::Tokenizer;

pub struct Writer {
    row_writer: RowWriter,
}

impl fmt::Debug for Writer {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.debug_struct("Writer").finish_non_exhaustive()
    }
}

pub fn write_tokn(
    path: impl AsRef<Path>,
    tokenizer: &[u8],
    options: WriteToknOptions,
) -> Result<Writer> {
    options.check()?;
    let token_count = Tokenizer::from_bytes(tokenizer)?.token_count();
    let mut file = File::create(path)?;
    file.write_all(&Header::new(&options).to_bytes())?;
    let mut row_writer =
        RowWriter::new(file, HEADER_SIZE as u64, options, 0, Directory::default())?;
    row_writer.write_tokenizer(tokenizer, token_count)?;
    Ok(Writer { row_writer })
}

impl Writer {
    pub fn add_row(&mut self, input: &[u16], output: &[u16], metadata: Option<&str>) -> Result<()> {
        self.row_writer.add_row(input, output, metadata)
    }

    pub fn finish(self) -> Result<()> {
        self.row_writer.finish()
    }
}
