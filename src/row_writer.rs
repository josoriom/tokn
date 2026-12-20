use std::fs::File;
use std::io::{Seek, SeekFrom, Write};

use crate::block_compressor::{ClosedBlock, CompressedBlock, compress_blocks};
use crate::directory::{BlockEntry, Directory};
use crate::error::{Error, Result};
use crate::frame::{FrameHeader, FrameKind, TOKEN_WIDTH, write_raw_frame};
use crate::header::Header;
use crate::metadata_block::PendingMetadata;
use crate::options::WriteToknOptions;
use crate::row_block::PendingRows;
use crate::tokenizer::MAX_TOKEN_COUNT;

const CLOSED_BLOCKS_PER_THREAD: usize = 4;

struct MetadataLink {
    block_index: usize,
    frame_start: u64,
}

pub(crate) struct RowWriter {
    file: File,
    position: u64,
    options: WriteToknOptions,
    tokenizer_offset: u64,
    token_count: usize,
    directory: Directory,
    rows: PendingRows,
    metadata: PendingMetadata,
    closed_blocks: Vec<ClosedBlock>,
    closed_block_limit: usize,
    metadata_frames: Vec<u8>,
    metadata_links: Vec<MetadataLink>,
}

impl RowWriter {
    pub(crate) fn new(
        mut file: File,
        position: u64,
        options: WriteToknOptions,
        tokenizer_offset: u64,
        directory: Directory,
    ) -> Result<Self> {
        file.seek(SeekFrom::Start(position))?;
        Ok(Self {
            file,
            position,
            options,
            tokenizer_offset,
            token_count: MAX_TOKEN_COUNT,
            directory,
            rows: PendingRows::default(),
            metadata: PendingMetadata::default(),
            closed_blocks: Vec::new(),
            closed_block_limit: rayon::current_num_threads() * CLOSED_BLOCKS_PER_THREAD,
            metadata_frames: Vec::new(),
            metadata_links: Vec::new(),
        })
    }

    pub(crate) fn set_token_count(&mut self, token_count: usize) {
        self.token_count = token_count;
    }

    pub(crate) fn write_tokenizer(&mut self, tokenizer: &[u8], token_count: usize) -> Result<()> {
        let frame_header = FrameHeader::new(FrameKind::Tokenizer, 0, 0);
        self.tokenizer_offset = self.position;
        self.position += write_raw_frame(&mut self.file, frame_header, &[tokenizer])?;
        self.token_count = token_count;
        Ok(())
    }

    pub(crate) fn add_row(
        &mut self,
        input: &[u16],
        output: &[u16],
        metadata: Option<&str>,
    ) -> Result<()> {
        self.check_token_ids(input)?;
        self.check_token_ids(output)?;
        self.rows.add_row(input, output)?;
        self.metadata.add_row(metadata)?;
        if self.rows.raw_size() >= self.options.block_size_limit {
            self.close_block()?;
        }
        Ok(())
    }

    pub(crate) fn finish(mut self) -> Result<()> {
        self.close_block()?;
        self.write_closed_blocks()?;
        self.write_metadata_frames()?;
        let directory_offset = self.position;
        self.write_directory()?;
        self.file.set_len(self.position)?;
        self.file.sync_data()?;
        self.write_header(directory_offset)
    }

    fn check_token_ids(&self, token_ids: &[u16]) -> Result<()> {
        match token_ids.iter().copied().max() {
            Some(largest_id) if usize::from(largest_id) >= self.token_count => {
                Err(Error::UnknownTokenId(largest_id))
            }
            _ => Ok(()),
        }
    }

    fn close_block(&mut self) -> Result<()> {
        if self.rows.is_empty() {
            return Ok(());
        }
        self.closed_blocks.push(ClosedBlock {
            rows: std::mem::take(&mut self.rows),
            metadata: std::mem::take(&mut self.metadata),
        });
        if self.closed_blocks.len() >= self.closed_block_limit {
            self.write_closed_blocks()?;
        }
        Ok(())
    }

    fn write_closed_blocks(&mut self) -> Result<()> {
        let closed_blocks = std::mem::take(&mut self.closed_blocks);
        let first_row = self.directory.row_count();
        let compression_level = self.options.compression_level;
        for block in compress_blocks(closed_blocks, first_row, compression_level)? {
            self.write_block(block)?;
        }
        Ok(())
    }

    fn write_block(&mut self, block: CompressedBlock) -> Result<()> {
        self.file.write_all(&block.rows_frame)?;
        let block_entry = BlockEntry {
            rows_offset: self.position,
            metadata_offset: 0,
            first_row: block.first_row,
            row_count: block.row_count,
            element_width: TOKEN_WIDTH,
        };
        self.position += block.rows_frame.len() as u64;
        let block_index = self.directory.add_block(block_entry, &block.row_lengths);
        if let Some(metadata_frame) = &block.metadata_frame {
            self.keep_metadata_frame(block_index, metadata_frame);
        }
        Ok(())
    }

    fn keep_metadata_frame(&mut self, block_index: usize, metadata_frame: &[u8]) {
        self.metadata_links.push(MetadataLink {
            block_index,
            frame_start: self.metadata_frames.len() as u64,
        });
        self.metadata_frames.extend_from_slice(metadata_frame);
    }

    fn write_metadata_frames(&mut self) -> Result<()> {
        for link in &self.metadata_links {
            self.directory
                .set_metadata_offset(link.block_index, self.position + link.frame_start);
        }
        self.file.write_all(&self.metadata_frames)?;
        self.position += self.metadata_frames.len() as u64;
        Ok(())
    }

    fn write_directory(&mut self) -> Result<()> {
        let frame_header = FrameHeader::new(FrameKind::Directory, 0, 0);
        let payload_parts = self.directory.get_payload_parts();
        self.position += write_raw_frame(&mut self.file, frame_header, &payload_parts)?;
        Ok(())
    }

    fn write_header(&mut self, directory_offset: u64) -> Result<()> {
        let header = Header {
            compression_level: self.options.compression_level,
            block_size_limit: self.options.block_size_limit,
            tokenizer_offset: self.tokenizer_offset,
            directory_offset,
            row_count: self.directory.row_count(),
            block_count: self.directory.block_count() as u64,
            file_size: self.position,
        };
        self.file.seek(SeekFrom::Start(0))?;
        self.file.write_all(&header.to_bytes())?;
        self.file.sync_data()?;
        Ok(())
    }
}
