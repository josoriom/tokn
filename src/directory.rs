use crate::bytes::{get_u32, get_u64, put_u32, put_u64, to_usize};
use crate::error::{Error, Result};
use crate::frame::{FRAME_HEADER_SIZE, Frame, FrameKind};
use crate::header::Header;

pub(crate) const BLOCK_ENTRY_SIZE: usize = 32;
pub(crate) const ROW_ENTRY_SIZE: usize = 8;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct BlockEntry {
    pub rows_offset: u64,
    pub metadata_offset: u64,
    pub first_row: u64,
    pub row_count: u32,
    pub element_width: u8,
}

impl BlockEntry {
    fn to_bytes(self) -> [u8; BLOCK_ENTRY_SIZE] {
        let mut bytes = [0u8; BLOCK_ENTRY_SIZE];
        put_u64(&mut bytes, 0, self.rows_offset);
        put_u64(&mut bytes, 8, self.metadata_offset);
        put_u64(&mut bytes, 16, self.first_row);
        put_u32(&mut bytes, 24, self.row_count);
        bytes[28] = self.element_width;
        bytes
    }

    fn from_bytes(bytes: &[u8; BLOCK_ENTRY_SIZE]) -> Self {
        Self {
            rows_offset: get_u64(bytes, 0),
            metadata_offset: get_u64(bytes, 8),
            first_row: get_u64(bytes, 16),
            row_count: get_u32(bytes, 24),
            element_width: bytes[28],
        }
    }

    pub(crate) fn has_metadata(&self) -> bool {
        self.metadata_offset != 0
    }

    pub(crate) fn end_row(&self) -> u64 {
        self.first_row + u64::from(self.row_count)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct RowLengths {
    pub input: usize,
    pub output: usize,
}

impl RowLengths {
    pub(crate) fn total(&self) -> usize {
        self.input + self.output
    }
}

#[derive(Clone, Copy)]
pub(crate) struct RowTable<'file> {
    bytes: &'file [u8],
}

impl<'file> RowTable<'file> {
    pub(crate) fn new(bytes: &'file [u8]) -> Self {
        Self { bytes }
    }

    pub(crate) fn get_lengths(&self, row_index: u64) -> RowLengths {
        let offset = row_index as usize * ROW_ENTRY_SIZE;
        RowLengths {
            input: get_u32(self.bytes, offset) as usize,
            output: get_u32(self.bytes, offset + 4) as usize,
        }
    }

    pub(crate) fn get_block_lengths(&self, block: &BlockEntry) -> impl Iterator<Item = RowLengths> {
        let table = *self;
        (block.first_row..block.end_row()).map(move |row_index| table.get_lengths(row_index))
    }

    pub(crate) fn count_tokens(&self, first_row: u64, end_row: u64) -> usize {
        (first_row..end_row)
            .map(|row_index| self.get_lengths(row_index).total())
            .sum()
    }
}

pub(crate) fn find_block(blocks: &[BlockEntry], row_index: u64) -> Option<usize> {
    let block_index = blocks.partition_point(|block| block.end_row() <= row_index);
    (block_index < blocks.len()).then_some(block_index)
}

pub(crate) struct StoredDirectory<'file> {
    pub blocks: Vec<BlockEntry>,
    pub row_table: &'file [u8],
    pub row_table_offset: usize,
}

impl<'file> StoredDirectory<'file> {
    pub(crate) fn find(file_bytes: &'file [u8], header: &Header) -> Result<Self> {
        Self::read(file_bytes, header).map_err(|_| Error::Incomplete)
    }

    fn read(file_bytes: &'file [u8], header: &Header) -> Result<Self> {
        let frame = Frame::find_kind(file_bytes, header.directory_offset, FrameKind::Directory)?;
        frame.check_payload()?;
        let block_table_size = to_usize(header.block_count)?
            .checked_mul(BLOCK_ENTRY_SIZE)
            .ok_or_else(|| Error::damaged("too many blocks"))?;
        let row_table_size = to_usize(header.row_count)?
            .checked_mul(ROW_ENTRY_SIZE)
            .ok_or_else(|| Error::damaged("too many rows"))?;
        let directory_size = block_table_size
            .checked_add(row_table_size)
            .ok_or_else(|| Error::damaged("directory is too large"))?;
        if frame.stored_payload.len() != directory_size {
            return Err(Error::damaged("directory size does not match the header"));
        }
        let (block_table, row_table) = frame.stored_payload.split_at(block_table_size);
        let blocks = read_block_entries(block_table, header.row_count)?;
        let payload_offset = to_usize(header.directory_offset)? + FRAME_HEADER_SIZE;
        Ok(Self {
            blocks,
            row_table,
            row_table_offset: payload_offset + block_table_size,
        })
    }
}

fn read_block_entries(block_table: &[u8], row_count: u64) -> Result<Vec<BlockEntry>> {
    let blocks: Vec<BlockEntry> = block_table
        .as_chunks::<BLOCK_ENTRY_SIZE>()
        .0
        .iter()
        .map(BlockEntry::from_bytes)
        .collect();
    let mut next_row = 0u64;
    for block in &blocks {
        if block.first_row != next_row || block.row_count == 0 {
            return Err(Error::damaged("blocks do not follow each other"));
        }
        next_row = block.end_row();
    }
    if next_row != row_count {
        return Err(Error::damaged("blocks do not hold every row"));
    }
    Ok(blocks)
}

#[derive(Default)]
pub(crate) struct Directory {
    blocks: Vec<BlockEntry>,
    block_table: Vec<u8>,
    row_table: Vec<u8>,
}

impl Directory {
    pub(crate) fn from_stored(stored: StoredDirectory<'_>) -> Self {
        Self {
            blocks: stored.blocks,
            block_table: Vec::new(),
            row_table: stored.row_table.to_vec(),
        }
    }

    pub(crate) fn row_count(&self) -> u64 {
        (self.row_table.len() / ROW_ENTRY_SIZE) as u64
    }

    pub(crate) fn block_count(&self) -> usize {
        self.blocks.len()
    }

    pub(crate) fn add_block(&mut self, block: BlockEntry, row_lengths: &[u32]) -> usize {
        self.blocks.push(block);
        self.row_table.reserve(row_lengths.len() * 4);
        for length in row_lengths {
            self.row_table.extend_from_slice(&length.to_le_bytes());
        }
        self.blocks.len() - 1
    }

    pub(crate) fn find_block_of_first_row(&self, first_row: u64) -> Option<usize> {
        self.blocks
            .binary_search_by_key(&first_row, |block| block.first_row)
            .ok()
    }

    pub(crate) fn get_block_row_count(&self, block_index: usize) -> u32 {
        self.blocks[block_index].row_count
    }

    pub(crate) fn set_metadata_offset(&mut self, block_index: usize, metadata_offset: u64) {
        self.blocks[block_index].metadata_offset = metadata_offset;
    }

    pub(crate) fn get_payload_parts(&mut self) -> [&[u8]; 2] {
        self.block_table.clear();
        self.block_table
            .reserve(self.blocks.len() * BLOCK_ENTRY_SIZE);
        for block in &self.blocks {
            self.block_table.extend_from_slice(&block.to_bytes());
        }
        [&self.block_table, &self.row_table]
    }
}
