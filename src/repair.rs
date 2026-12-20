use std::fs::{File, OpenOptions};
use std::path::Path;

use memmap2::Mmap;

use crate::directory::{BlockEntry, Directory};
use crate::error::{Error, Result};
use crate::frame::{Frame, FrameKind};
use crate::header::{HEADER_SIZE, Header, check_magic};
use crate::options::{RepairToknOptions, WriteToknOptions};
use crate::row_block::RowPayload;
use crate::row_writer::RowWriter;

pub fn repair_tokn(path: impl AsRef<Path>, options: RepairToknOptions) -> Result<()> {
    options.check()?;
    let file = OpenOptions::new().read(true).write(true).open(path)?;
    let (write_options, found) = search_file(&file)?;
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

fn search_file(file: &File) -> Result<(WriteToknOptions, FoundFrames)> {
    let file_bytes = unsafe { Mmap::map(file)? };
    check_magic(&file_bytes)?;
    let write_options = match Header::from_bytes(&file_bytes) {
        Ok(header) => header.get_options(),
        Err(Error::Incomplete) => WriteToknOptions::default(),
        Err(error) => return Err(error),
    };
    Ok((write_options, find_frames(&file_bytes)))
}

fn find_frames(file_bytes: &[u8]) -> FoundFrames {
    let mut found = FoundFrames {
        tokenizer_offset: None,
        directory: Directory::default(),
        data_end: HEADER_SIZE as u64,
    };
    let mut offset = HEADER_SIZE as u64;
    while let Ok(frame) = Frame::find(file_bytes, offset) {
        if keep_frame(&mut found, &frame, offset).is_err() {
            break;
        }
        offset += frame.size();
        if frame.header.kind != FrameKind::Directory {
            found.data_end = offset;
        }
    }
    found
}

fn keep_frame(found: &mut FoundFrames, frame: &Frame<'_>, offset: u64) -> Result<()> {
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
    frame.check_payload()?;
    let block_index = directory
        .find_block_of_first_row(frame.header.first_row)
        .ok_or_else(|| Error::damaged("metadata has no row block"))?;
    directory.set_metadata_offset(block_index, offset);
    Ok(())
}
