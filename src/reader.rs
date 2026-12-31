use std::borrow::Cow;
use std::fmt;
use std::fs::File;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

use memmap2::Mmap;

use crate::block::{Block, Row};
use crate::block_cache::BlockCache;
use crate::directory::{BlockEntry, RowTable, StoredDirectory, find_block};
use crate::error::{Error, Result};
use crate::file_lock::lock_shared;
use crate::frame::{FRAME_HEADER_SIZE, Frame, FrameKind, TOKEN_WIDTH};
use crate::header::Header;
use crate::metadata_block::MetadataBlock;
use crate::options::ParseToknOptions;
use crate::row_block::{RowPayload, get_payload_size};

pub struct Reader {
    file_bytes: Mmap,
    _locked_file: File,
    header: Header,
    blocks: Vec<BlockEntry>,
    row_table: Range<usize>,
    tokenizer: Range<usize>,
    block_cache: BlockCache<Block>,
    metadata_cache: BlockCache<MetadataBlock>,
    #[cfg(test)]
    decode_count: AtomicUsize,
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
    lock_shared(&file)?;
    let file_bytes = unsafe { Mmap::map(&file)? };
    let header = Header::from_finished_file(&file_bytes)?;
    let directory = StoredDirectory::find(&file_bytes, &header)?;
    let row_table_end = directory.row_table_offset + directory.row_table.len();
    let row_table = directory.row_table_offset..row_table_end;
    let blocks = directory.blocks;
    let tokenizer = find_tokenizer_range(&file_bytes, &header)?;
    Ok(Reader {
        file_bytes,
        _locked_file: file,
        header,
        blocks,
        row_table,
        tokenizer,
        block_cache: BlockCache::new(options.cached_block_count),
        metadata_cache: BlockCache::new(options.cached_block_count),
        #[cfg(test)]
        decode_count: AtomicUsize::new(0),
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

    pub fn read_row(&self, row_index: u64) -> Result<Row> {
        let block_index = self.find_block(row_index)?;
        let block = self.read_cached_block(block_index)?;
        Ok(block.get_row((row_index - block.first_row()) as usize))
    }

    pub fn read_block(&self, block_index: usize) -> Result<Block> {
        #[cfg(test)]
        self.decode_count.fetch_add(1, Ordering::Relaxed);
        let block = self.get_block_entry(block_index)?;
        let row_table = self.row_table();
        let token_count = row_table.count_tokens(block.first_row, block.end_row());
        let payload = self.read_rows_payload(block, token_count)?;
        let row_payload = RowPayload::new(&payload, block.row_count)?;
        Ok(Block::new(
            block.first_row,
            row_payload.read_all_tokens(),
            row_table.get_block_lengths(block),
        ))
    }

    pub fn read_metadata(&self, row_index: u64) -> Result<Option<String>> {
        let block_index = self.find_block(row_index)?;
        let block = &self.blocks[block_index];
        if !block.has_metadata() {
            return Ok(None);
        }
        let metadata_block = self.read_cached_metadata_block(block_index)?;
        metadata_block.get_metadata((row_index - block.first_row) as usize)
    }

    fn read_cached_metadata_block(&self, block_index: usize) -> Result<Arc<MetadataBlock>> {
        self.metadata_cache
            .find_or_load(block_index, || self.read_metadata_block(block_index))
    }

    fn read_metadata_block(&self, block_index: usize) -> Result<MetadataBlock> {
        #[cfg(test)]
        self.decode_count.fetch_add(1, Ordering::Relaxed);
        let block = &self.blocks[block_index];
        let frame = Frame::find_kind(&self.file_bytes, block.metadata_offset, FrameKind::Metadata)?;
        if frame.header.row_count != block.row_count || frame.header.first_row != block.first_row {
            return Err(Error::damaged("metadata does not match the directory"));
        }
        let payload = frame.read_payload()?;
        MetadataBlock::new(&payload, block.row_count)
    }

    fn read_cached_block(&self, block_index: usize) -> Result<Arc<Block>> {
        self.block_cache
            .find_or_load(block_index, || self.read_block(block_index))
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

    fn read_rows_payload(&self, block: &BlockEntry, token_count: usize) -> Result<Cow<'_, [u8]>> {
        if block.element_width != TOKEN_WIDTH {
            return Err(Error::UnsupportedElementWidth(block.element_width));
        }
        let frame = Frame::find_kind(&self.file_bytes, block.rows_offset, FrameKind::Rows)?;
        let expected_size = get_payload_size(block.row_count as usize, token_count) as u64;
        if frame.header.row_count != block.row_count
            || frame.header.first_row != block.first_row
            || frame.header.raw_size != expected_size
        {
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

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Barrier;
    use std::sync::atomic::Ordering;
    use std::thread;

    use super::*;
    use crate::options::WriteToknOptions;
    use crate::tokenizer::Tokenizer;
    use crate::writer::write_tokn;

    const ROW_COUNT: u64 = 400;
    const THREAD_COUNT: usize = 8;

    struct TestFile {
        path: PathBuf,
    }

    impl TestFile {
        fn new(name: &str) -> Self {
            let file_name = format!("tokn_reader_{}_{}.tokn", std::process::id(), name);
            let path = std::env::temp_dir().join(file_name);
            write_test_file(&path);
            Self { path }
        }
    }

    impl Drop for TestFile {
        fn drop(&mut self) {
            let _ = std::fs::remove_file(&self.path);
        }
    }

    fn write_test_file(path: &Path) {
        let options = WriteToknOptions {
            block_size_limit: 4096,
            ..Default::default()
        };
        let tokenizer = Tokenizer::new().to_bytes();
        let mut writer = write_tokn(path, &tokenizer, options).unwrap();
        let input: Vec<u16> = (0..200).map(|token| token % 250).collect();
        let output: Vec<u16> = (0..200).map(|token| (token * 7) % 250).collect();
        for row_index in 0..ROW_COUNT {
            let metadata = format!("row {row_index}");
            writer.add_row(&input, &output, Some(&metadata)).unwrap();
        }
        writer.finish().unwrap();
    }

    fn open_test_file(file: &TestFile) -> Reader {
        let options = ParseToknOptions {
            cached_block_count: ROW_COUNT as usize,
        };
        parse_tokn(&file.path, options).unwrap()
    }

    fn read_from_many_threads(reader: &Reader, read: impl Fn(&Reader, u64) + Sync) {
        let barrier = Barrier::new(THREAD_COUNT);
        thread::scope(|scope| {
            for _ in 0..THREAD_COUNT {
                scope.spawn(|| {
                    for row_index in 0..ROW_COUNT {
                        let block_index = reader.find_block(row_index).unwrap();
                        if reader.blocks[block_index].first_row == row_index {
                            barrier.wait();
                        }
                        read(reader, row_index);
                    }
                });
            }
        });
    }

    #[test]
    fn threads_that_miss_the_same_block_decode_it_once() {
        let file = TestFile::new("single_flight_blocks");
        let reader = open_test_file(&file);
        assert!(reader.block_count() > 10);
        read_from_many_threads(&reader, |reader, row_index| {
            reader.read_row(row_index).unwrap();
        });
        let decode_count = reader.decode_count.load(Ordering::Relaxed);
        assert_eq!(decode_count, reader.block_count());
    }

    #[test]
    fn threads_that_miss_the_same_metadata_block_decode_it_once() {
        let file = TestFile::new("single_flight_metadata");
        let reader = open_test_file(&file);
        read_from_many_threads(&reader, |reader, row_index| {
            let metadata = reader.read_metadata(row_index).unwrap();
            assert_eq!(metadata, Some(format!("row {row_index}")));
        });
        let decode_count = reader.decode_count.load(Ordering::Relaxed);
        assert_eq!(decode_count, reader.block_count());
    }
}
