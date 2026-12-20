use cosmoz::{CompressOptions, EncodeError, Encoder};
use rayon::prelude::*;

use crate::error::{Error, Result};
use crate::frame::{FrameHeader, FrameKind, add_compressed_frame};
use crate::metadata_block::PendingMetadata;
use crate::row_block::PendingRows;

pub(crate) struct ClosedBlock {
    pub rows: PendingRows,
    pub metadata: PendingMetadata,
}

pub(crate) struct CompressedBlock {
    pub first_row: u64,
    pub row_count: u32,
    pub row_lengths: Vec<u32>,
    pub rows_frame: Vec<u8>,
    pub metadata_frame: Option<Vec<u8>>,
}

struct BlockEncoder {
    encoder: Encoder,
    payload: Vec<u8>,
}

impl BlockEncoder {
    fn new(compression_level: u8) -> std::result::Result<Self, EncodeError> {
        let encoder = Encoder::new(&CompressOptions {
            level: compression_level,
            checksum: false,
        })?;
        Ok(Self {
            encoder,
            payload: Vec::new(),
        })
    }

    fn compress_block(&mut self, first_row: u64, block: ClosedBlock) -> Result<CompressedBlock> {
        let row_count = block.rows.row_count();
        let rows_header = FrameHeader::new(FrameKind::Rows, first_row, row_count);
        block.rows.fill_payload(&mut self.payload);
        let rows_frame = self.compress_frame(rows_header)?;
        let metadata_frame = if block.metadata.has_text() {
            let metadata_header = FrameHeader::new(FrameKind::Metadata, first_row, row_count);
            block.metadata.fill_payload(&mut self.payload);
            Some(self.compress_frame(metadata_header)?)
        } else {
            None
        };
        Ok(CompressedBlock {
            first_row,
            row_count,
            row_lengths: block.rows.take_lengths(),
            rows_frame,
            metadata_frame,
        })
    }

    fn compress_frame(&mut self, frame_header: FrameHeader) -> Result<Vec<u8>> {
        let mut frame = Vec::new();
        add_compressed_frame(&mut frame, frame_header, &self.payload, &mut self.encoder)?;
        Ok(frame)
    }
}

pub(crate) fn compress_blocks(
    blocks: Vec<ClosedBlock>,
    first_row: u64,
    compression_level: u8,
) -> Result<Vec<CompressedBlock>> {
    let first_rows = find_first_rows(&blocks, first_row);
    blocks
        .into_par_iter()
        .zip(first_rows)
        .map_init(
            || BlockEncoder::new(compression_level),
            |block_encoder, (block, block_first_row)| match block_encoder {
                Ok(block_encoder) => block_encoder.compress_block(block_first_row, block),
                Err(error) => Err(Error::compress(*error)),
            },
        )
        .collect()
}

fn find_first_rows(blocks: &[ClosedBlock], first_row: u64) -> Vec<u64> {
    let mut next_row = first_row;
    blocks
        .iter()
        .map(|block| {
            let block_first_row = next_row;
            next_row += u64::from(block.rows.row_count());
            block_first_row
        })
        .collect()
}
