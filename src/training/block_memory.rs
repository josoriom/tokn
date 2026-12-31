use crate::block::get_block_memory_size;
use crate::error::Result;
use crate::reader::Reader;
use crate::row_block::get_payload_size;
use crate::training::window::RowSlot;

#[derive(Clone, Copy, Debug)]
pub(crate) struct BlockMemory {
    pub ready_size: usize,
    pub decoding_size: usize,
}

pub(crate) fn find_block_memory(reader: &Reader) -> Result<Vec<BlockMemory>> {
    (0..reader.block_count())
        .map(|block_index| get_block_memory(reader, block_index))
        .collect()
}

fn get_block_memory(reader: &Reader, block_index: usize) -> Result<BlockMemory> {
    let row_count = reader.get_block_row_count(block_index)?;
    let token_count = reader.get_block_token_count(block_index)?;
    let block_size = get_block_memory_size(row_count, token_count);
    let ready_size = block_size + row_count * size_of::<RowSlot>();
    let payload_size = get_payload_size(row_count, token_count);
    Ok(BlockMemory {
        ready_size,
        decoding_size: ready_size + payload_size,
    })
}
