use std::borrow::Cow;
use std::fmt;
use std::fs::File;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use memmap2::Mmap;

use crate::block::{Block, Row, get_block_memory_size};
use crate::block_cache::BlockCache;
use crate::directory::{BlockEntry, RowTable, StoredDirectory, find_block};
use crate::error::{Error, Result};
use crate::frame::{FRAME_HEADER_SIZE, Frame, FrameKind, TOKEN_WIDTH};
use crate::header::Header;
use crate::metadata_block::read_metadata;
use crate::options::ParseToknOptions;
use crate::row_block::RowPayload;

pub struct Reader {
    file_bytes: Mmap,
    header: Header,
    blocks: Vec<BlockEntry>,
    row_table: Range<usize>,
    tokenizer: Range<usize>,
    block_cache: BlockCache,
}

impl fmt::Debug for Reader {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("Reader")
            .field("row_count", &self.row_count())
            .field("block_count", &self.block_count())
            .finish_non_exhaustive()
    }
}

pub fn parse_tokn(path: impl AsRef<Path>, options: ParseToknOptions) -> Result<Reader> {
    options.check()?;
    let file = File::open(path)?;
    let file_bytes = unsafe { Mmap::map(&file)? };
    let header = Header::from_finished_file(&file_bytes)?;
    let directory = StoredDirectory::find(&file_bytes, &header)?;
    let row_table_end = directory.row_table_offset + directory.row_table.len();
    let row_table = directory.row_table_offset..row_table_end;
    let blocks = directory.blocks;
    let tokenizer = find_tokenizer_range(&file_bytes, &header)?;
    Ok(Reader {
        file_bytes,
        header,
        blocks,
        row_table,
        tokenizer,
        block_cache: BlockCache::new(options.cached_block_count),
    })
}

impl Reader {
    pub fn row_count(&self) -> u64 {
        self.header.row_count
    }

    pub fn block_count(&self) -> usize {
        self.blocks.len()
    }

    pub fn block_size_limit(&self) -> u64 {
        self.header.block_size_limit
    }

    pub fn get_tokenizer(&self) -> &[u8] {
        &self.file_bytes[self.tokenizer.clone()]
    }

    pub fn get_input_length(&self, row_index: u64) -> Result<usize> {
        self.check_row(row_index)?;
        Ok(self.row_table().get_lengths(row_index).input)
    }

    pub fn get_output_length(&self, row_index: u64) -> Result<usize> {
        self.check_row(row_index)?;
        Ok(self.row_table().get_lengths(row_index).output)
    }

    pub fn find_block(&self, row_index: u64) -> Result<usize> {
        find_block(&self.blocks, row_index).ok_or(Error::RowOutOfRange(row_index))
    }

    pub(crate) fn get_block_row_count(&self, block_index: usize) -> Result<usize> {
        Ok(self.get_block_entry(block_index)?.row_count as usize)
    }

    pub(crate) fn get_block_token_count(&self, block_index: usize) -> Result<usize> {
        let block = self.get_block_entry(block_index)?;
        Ok(self
            .row_table()
            .count_tokens(block.first_row, block.end_row()))
    }

    pub(crate) fn get_block_memory_size(&self, block_index: usize) -> Result<usize> {
        let row_count = self.get_block_row_count(block_index)?;
        let token_count = self.get_block_token_count(block_index)?;
        Ok(get_block_memory_size(row_count, token_count))
    }

    pub fn read_row(&self, row_index: u64) -> Result<Row> {
        let block_index = self.find_block(row_index)?;
        let block = self.read_cached_block(block_index)?;
        Ok(block.get_row((row_index - block.first_row()) as usize))
    }

    pub fn read_block(&self, block_index: usize) -> Result<Block> {
        let block = self.get_block_entry(block_index)?;
        let row_table = self.row_table();
        let payload = self.read_rows_payload(block)?;
        let row_payload = RowPayload::new(&payload, block.row_count)?;
        let token_count = row_table.count_tokens(block.first_row, block.end_row());
        if token_count != row_payload.token_count() {
            return Err(Error::damaged("block does not match the directory"));
        }
        Ok(Block::new(
            block.first_row,
            row_payload.read_all_tokens(),
            row_table.get_block_lengths(block),
        ))
    }

    pub fn read_metadata(&self, row_index: u64) -> Result<Option<String>> {
        let block = &self.blocks[self.find_block(row_index)?];
        if !block.has_metadata() {
            return Ok(None);
        }
        let frame = Frame::find_kind(&self.file_bytes, block.metadata_offset, FrameKind::Metadata)?;
        let payload = frame.read_payload()?;
        let row_in_block = (row_index - block.first_row) as usize;
        read_metadata(&payload, block.row_count, row_in_block)
    }

    fn read_cached_block(&self, block_index: usize) -> Result<Arc<Block>> {
        if let Some(block) = self.block_cache.find(block_index) {
            return Ok(block);
        }
        let block = Arc::new(self.read_block(block_index)?);
        self.block_cache.add(block_index, Arc::clone(&block));
        Ok(block)
    }

    fn row_table(&self) -> RowTable<'_> {
        RowTable::new(&self.file_bytes[self.row_table.clone()])
    }

    fn check_row(&self, row_index: u64) -> Result<()> {
        if row_index >= self.header.row_count {
            return Err(Error::RowOutOfRange(row_index));
        }
        Ok(())
    }

    fn get_block_entry(&self, block_index: usize) -> Result<&BlockEntry> {
        self.blocks
            .get(block_index)
            .ok_or(Error::BlockOutOfRange(block_index))
    }

    fn read_rows_payload(&self, block: &BlockEntry) -> Result<Cow<'_, [u8]>> {
        if block.element_width != TOKEN_WIDTH {
            return Err(Error::UnsupportedElementWidth(block.element_width));
        }
        let frame = Frame::find_kind(&self.file_bytes, block.rows_offset, FrameKind::Rows)?;
        if frame.header.row_count != block.row_count || frame.header.first_row != block.first_row {
            return Err(Error::damaged("block does not match the directory"));
        }
        frame.read_payload()
    }
}

fn find_tokenizer_range(file_bytes: &[u8], header: &Header) -> Result<Range<usize>> {
    let frame = Frame::find_tokenizer(file_bytes, header.tokenizer_offset)?;
    let start = header.tokenizer_offset as usize + FRAME_HEADER_SIZE;
    Ok(start..start + frame.stored_payload.len())
}
