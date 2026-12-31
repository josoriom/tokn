use std::fs::{File, OpenOptions};
use std::path::Path;

use memmap2::Mmap;

use crate::directory::{BlockEntry, Directory, StoredDirectory};
use crate::error::{Error, Result};
use crate::file_lock::lock_exclusive;
use crate::frame::{Frame, FrameKind};
use crate::header::{HEADER_SIZE, Header, check_magic};
use crate::metadata_block::MetadataBlock;
use crate::options::{RepairToknOptions, WriteToknOptions};
use crate::row_block::RowPayload;
use crate::row_writer::RowWriter;

pub fn repair_tokn(path: impl AsRef<Path>, options: RepairToknOptions) -> Result<()> {
    options.check()?;
    let file = OpenOptions::new().read(true).write(true).open(path)?;
    lock_exclusive(&file)?;
    let Some((write_options, found)) = search_file(&file)? else {
        return Ok(());
    };
    let tokenizer_offset = found
        .tokenizer_offset
        .ok_or_else(|| Error::damaged("no tokenizer found"))?;
    RowWriter::new(
        file,
        found.data_end,
        write_options,
        tokenizer_offset,
        found.directory,
    )?
    .finish()
}

struct FoundFrames {
    tokenizer_offset: Option<u64>,
    directory: Directory,
    data_end: u64,
}

fn search_file(file: &File) -> Result<Option<(WriteToknOptions, FoundFrames)>> {
    let file_bytes = unsafe { Mmap::map(file)? };
    check_magic(&file_bytes)?;
    if is_complete(&file_bytes)? {
        return Ok(None);
    }
    let write_options = match Header::from_bytes(&file_bytes) {
        Ok(header) => header.get_options(),
        Err(Error::Incomplete) => WriteToknOptions::default(),
        Err(error) => return Err(error),
    };
    Ok(Some((write_options, find_frames(&file_bytes)?)))
}

fn is_complete(file_bytes: &[u8]) -> Result<bool> {
    let Ok(header) = Header::from_finished_file(file_bytes) else {
        return Ok(false);
    };
    if StoredDirectory::find(file_bytes, &header).is_err() {
        return Ok(false);
    }
    Frame::find_tokenizer(file_bytes, header.tokenizer_offset)?;
    Ok(true)
}

fn find_frames(file_bytes: &[u8]) -> Result<FoundFrames> {
    let mut found = FoundFrames {
        tokenizer_offset: None,
        directory: Directory::default(),
        data_end: HEADER_SIZE as u64,
    };
    let mut offset = HEADER_SIZE as u64;
    while let Ok(frame) = Frame::find_intact(file_bytes, offset) {
        let is_kept = match keep_frame(&mut found, &frame, offset) {
            Err(Error::Io(error)) => return Err(Error::Io(error)),
            result => result.is_ok(),
        };
        if !is_kept && frame.header.kind == FrameKind::Tokenizer {
            break;
        }
        offset += frame.size();
        if is_kept && frame.header.kind != FrameKind::Directory {
            found.data_end = offset;
        }
    }
    Ok(found)
}

fn keep_frame(found: &mut FoundFrames, frame: &Frame<'_>, offset: u64) -> Result<()> {
    frame.header.check_supported()?;
    match frame.header.kind {
        FrameKind::Tokenizer => {
            frame.check_payload()?;
            found.tokenizer_offset = Some(offset);
        }
        FrameKind::Rows => keep_rows_frame(&mut found.directory, frame, offset)?,
        FrameKind::Metadata => keep_metadata_frame(&mut found.directory, frame, offset)?,
        FrameKind::Directory => {}
    }
    Ok(())
}

fn keep_rows_frame(directory: &mut Directory, frame: &Frame<'_>, offset: u64) -> Result<()> {
    if frame.header.first_row != directory.row_count() || frame.header.row_count == 0 {
        return Err(Error::damaged("blocks do not follow each other"));
    }
    let payload = frame.read_payload()?;
    let row_lengths = RowPayload::new(&payload, frame.header.row_count)?.read_lengths()?;
    let block = BlockEntry {
        rows_offset: offset,
        metadata_offset: 0,
        first_row: frame.header.first_row,
        row_count: frame.header.row_count,
        element_width: frame.header.element_width,
    };
    directory.add_block(block, &row_lengths);
    Ok(())
}

fn keep_metadata_frame(directory: &mut Directory, frame: &Frame<'_>, offset: u64) -> Result<()> {
    let block_index = directory
        .find_block_of_first_row(frame.header.first_row)
        .ok_or_else(|| Error::damaged("metadata has no row block"))?;
    if frame.header.row_count != directory.get_block_row_count(block_index) {
        return Err(Error::damaged("metadata does not match its row block"));
    }
    MetadataBlock::new(&frame.read_payload()?, frame.header.row_count)?;
    directory.set_metadata_offset(block_index, offset);
    Ok(())
}
