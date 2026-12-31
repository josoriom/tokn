use std::fmt;
use std::fs::{File, OpenOptions};
use std::path::Path;

use memmap2::Mmap;

use crate::directory::{Directory, StoredDirectory};
use crate::error::{Error, Result};
use crate::file_lock::lock_exclusive;
use crate::frame::Frame;
use crate::header::Header;
use crate::options::AppendToknOptions;
use crate::row_writer::RowWriter;
use crate::tokenizer::Tokenizer;

pub struct Appender {
    row_writer: RowWriter,
    tokenizer: Tokenizer,
}

struct StoredFile {
    header: Header,
    directory: Directory,
    tokenizer: Tokenizer,
}

impl fmt::Debug for Appender {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Appender")
            .field("token_count", &self.tokenizer.token_count())
            .finish_non_exhaustive()
    }
}

pub fn append_tokn(path: impl AsRef<Path>, options: AppendToknOptions) -> Result<Appender> {
    options.check()?;
    let file = OpenOptions::new().read(true).write(true).open(path)?;
    lock_exclusive(&file)?;
    let stored = read_stored_file(&file)?;
    let write_options = stored.header.get_options();
    write_options.check_compression_level()?;
    let mut row_writer = RowWriter::new(
        file,
        stored.header.directory_offset,
        write_options,
        stored.header.tokenizer_offset,
        stored.directory,
    )?;
    row_writer.set_token_count(stored.tokenizer.token_count());
    Ok(Appender {
        row_writer,
        tokenizer: stored.tokenizer,
    })
}

impl Appender {
    pub fn set_tokenizer(&mut self, tokenizer: &[u8]) -> Result<()> {
        let new_tokenizer = Tokenizer::from_bytes(tokenizer)?;
        if !new_tokenizer.extends(&self.tokenizer) {
            return Err(Error::TokenizerChangesOldTokens);
        }
        if new_tokenizer == self.tokenizer {
            return Ok(());
        }
        self.row_writer
            .write_tokenizer(tokenizer, new_tokenizer.token_count())?;
        self.tokenizer = new_tokenizer;
        Ok(())
    }

    pub fn add_row(&mut self, input: &[u16], output: &[u16], metadata: Option<&str>) -> Result<()> {
        self.row_writer.add_row(input, output, metadata)
    }

    pub fn finish(self) -> Result<()> {
        self.row_writer.finish()
    }
}

fn read_stored_file(file: &File) -> Result<StoredFile> {
    let file_bytes = unsafe { Mmap::map(file)? };
    let header = Header::from_finished_file(&file_bytes)?;
    let stored_directory = StoredDirectory::find(&file_bytes, &header)?;
    let directory = Directory::from_stored(stored_directory);
    let tokenizer_frame = Frame::find_tokenizer(&file_bytes, header.tokenizer_offset)?;
    let tokenizer = Tokenizer::from_bytes(tokenizer_frame.stored_payload)?;
    Ok(StoredFile {
        header,
        directory,
        tokenizer,
    })
}
