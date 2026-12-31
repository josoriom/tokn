use std::path::{Path, PathBuf};

use tokn::{Error, ParseToknOptions, Tokenizer, WriteToknOptions, parse_tokn, write_tokn};

const HEADER_SIZE: usize = 128;
const HEADER_CHECKSUM_FIELD: usize = HEADER_SIZE - 4;
const ROW_COUNT_FIELD: usize = 40;
const BLOCK_COUNT_FIELD: usize = 48;
const FRAME_HEADER_SIZE: usize = 48;
const FRAME_ELEMENT_WIDTH_FIELD: usize = 5;
const FRAME_CODEC_FIELD: usize = 6;
const FRAME_STORED_SIZE_FIELD: usize = 8;
const FRAME_RAW_SIZE_FIELD: usize = 16;
const FRAME_PAYLOAD_CHECKSUM_FIELD: usize = 40;
const FRAME_CHECKSUM_FIELD: usize = 44;
const FRAME_ROW_COUNT_FIELD: usize = 32;
const METADATA_OFFSET_FIELD: usize = 8;
const BLOCK_ENTRY_SIZE: usize = 32;
const ROW_ENTRY_SIZE: usize = 8;
const LENGTHS_SIZE_PER_ROW: u64 = 8;
const TOKEN_SIZE: u64 = 2;

struct TestFile {
    path: PathBuf,
}

impl TestFile {
    fn new(name: &str) -> Self {
        let file_name = format!("tokn_{}_crafted_{}.tokn", std::process::id(), name);
        Self {
            path: std::env::temp_dir().join(file_name),
        }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn read_bytes(&self) -> Vec<u8> {
        std::fs::read(&self.path).unwrap()
    }

    fn write_bytes(&self, bytes: &[u8]) {
        std::fs::write(&self.path, bytes).unwrap()
    }
}

impl Drop for TestFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn write_file(path: &Path, row_count: usize) {
    write_file_with_metadata(path, row_count, None);
}

fn write_file_with_metadata(path: &Path, row_count: usize, metadata: Option<&str>) {
    let tokenizer = Tokenizer::new().to_bytes();
    let mut writer = write_tokn(path, &tokenizer, WriteToknOptions::default()).unwrap();
    for row_index in 0..row_count {
        let token = (row_index % 200) as u16;
        writer.add_row(&[token, 1, 2], &[3], metadata).unwrap();
    }
    writer.finish().unwrap();
}

fn get_u64(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

fn put_u32(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

fn seal_header(bytes: &mut [u8]) {
    let checksum = crc32fast::hash(&bytes[..HEADER_CHECKSUM_FIELD]);
    put_u32(bytes, HEADER_CHECKSUM_FIELD, checksum);
}

fn seal_frame(bytes: &mut [u8], frame_start: usize) {
    let stored_size = get_u64(bytes, frame_start + FRAME_STORED_SIZE_FIELD) as usize;
    let payload_start = frame_start + FRAME_HEADER_SIZE;
    let payload_checksum = crc32fast::hash(&bytes[payload_start..payload_start + stored_size]);
    put_u32(
        bytes,
        frame_start + FRAME_PAYLOAD_CHECKSUM_FIELD,
        payload_checksum,
    );
    let checksum_field = frame_start + FRAME_CHECKSUM_FIELD;
    let checksum = crc32fast::hash(&bytes[frame_start..checksum_field]);
    put_u32(bytes, checksum_field, checksum);
}

fn get_tokenizer_offset(bytes: &[u8]) -> usize {
    get_u64(bytes, 24) as usize
}

fn get_directory_offset(bytes: &[u8]) -> usize {
    get_u64(bytes, 32) as usize
}

fn get_first_rows_frame(bytes: &[u8]) -> usize {
    let directory_payload = get_directory_offset(bytes) + FRAME_HEADER_SIZE;
    get_u64(bytes, directory_payload) as usize
}

fn get_first_metadata_frame(bytes: &[u8]) -> usize {
    let directory_payload = get_directory_offset(bytes) + FRAME_HEADER_SIZE;
    get_u64(bytes, directory_payload + METADATA_OFFSET_FIELD) as usize
}

#[test]
fn a_header_whose_directory_sizes_overflow_is_refused() {
    let file = TestFile::new("directory_size_overflow");
    write_file(file.path(), 0);
    let mut bytes = file.read_bytes();
    put_u64(&mut bytes, BLOCK_COUNT_FIELD, 1 << 58);
    put_u64(&mut bytes, ROW_COUNT_FIELD, 1 << 60);
    seal_header(&mut bytes);
    file.write_bytes(&bytes);
    assert!(matches!(
        parse_tokn(file.path(), ParseToknOptions::default()),
        Err(Error::Incomplete)
    ));
}

#[test]
fn a_raw_rows_frame_whose_sizes_differ_is_refused() {
    let file = TestFile::new("raw_rows_frame");
    write_file(file.path(), 10);
    let mut bytes = file.read_bytes();
    let frame_start = get_first_rows_frame(&bytes);
    bytes[frame_start + FRAME_CODEC_FIELD] = 0;
    let stored_size = 10 * LENGTHS_SIZE_PER_ROW + TOKEN_SIZE;
    put_u64(
        &mut bytes,
        frame_start + FRAME_STORED_SIZE_FIELD,
        stored_size,
    );
    seal_frame(&mut bytes, frame_start);
    file.write_bytes(&bytes);
    let reader = parse_tokn(file.path(), ParseToknOptions::default()).unwrap();
    assert!(matches!(reader.read_block(0), Err(Error::Damaged(_))));
    assert!(matches!(reader.read_row(9), Err(Error::Damaged(_))));
}

#[test]
fn a_directory_that_claims_huge_rows_is_refused_before_memory_is_taken() {
    let file = TestFile::new("huge_row_lengths");
    let row_count = 60_000usize;
    write_file(file.path(), row_count);
    let mut bytes = file.read_bytes();
    let directory_start = get_directory_offset(&bytes);
    let row_table_start = directory_start + FRAME_HEADER_SIZE + BLOCK_ENTRY_SIZE;
    for row_index in 0..row_count {
        let entry = row_table_start + row_index * ROW_ENTRY_SIZE;
        put_u32(&mut bytes, entry, u32::MAX);
        put_u32(&mut bytes, entry + 4, u32::MAX);
    }
    seal_frame(&mut bytes, directory_start);
    let frame_start = get_first_rows_frame(&bytes);
    let token_count = row_count as u64 * 2 * u64::from(u32::MAX);
    let raw_size = row_count as u64 * LENGTHS_SIZE_PER_ROW + token_count * TOKEN_SIZE;
    put_u64(&mut bytes, frame_start + FRAME_RAW_SIZE_FIELD, raw_size);
    seal_frame(&mut bytes, frame_start);
    file.write_bytes(&bytes);
    let reader = parse_tokn(file.path(), ParseToknOptions::default()).unwrap();
    assert!(matches!(reader.read_block(0), Err(Error::Damaged(_))));
    assert!(matches!(reader.read_row(0), Err(Error::Damaged(_))));
}

#[test]
fn an_unknown_codec_in_a_frame_header_is_refused() {
    let file = TestFile::new("unknown_codec");
    write_file(file.path(), 10);
    let mut bytes = file.read_bytes();
    let frame_start = get_tokenizer_offset(&bytes);
    bytes[frame_start + FRAME_CODEC_FIELD] = 9;
    seal_frame(&mut bytes, frame_start);
    file.write_bytes(&bytes);
    assert!(matches!(
        parse_tokn(file.path(), ParseToknOptions::default()),
        Err(Error::UnsupportedCodec(9))
    ));
}

#[test]
fn an_unknown_element_width_in_a_frame_header_is_refused() {
    let file = TestFile::new("unknown_element_width");
    write_file(file.path(), 10);
    let mut bytes = file.read_bytes();
    let frame_start = get_first_rows_frame(&bytes);
    bytes[frame_start + FRAME_ELEMENT_WIDTH_FIELD] = 4;
    seal_frame(&mut bytes, frame_start);
    file.write_bytes(&bytes);
    let reader = parse_tokn(file.path(), ParseToknOptions::default()).unwrap();
    assert!(matches!(
        reader.read_block(0),
        Err(Error::UnsupportedElementWidth(4))
    ));
}

#[test]
fn a_compressed_tokenizer_frame_is_refused() {
    let file = TestFile::new("compressed_tokenizer");
    write_file(file.path(), 10);
    let mut bytes = file.read_bytes();
    let frame_start = get_tokenizer_offset(&bytes);
    bytes[frame_start + FRAME_CODEC_FIELD] = 1;
    seal_frame(&mut bytes, frame_start);
    file.write_bytes(&bytes);
    assert!(matches!(
        parse_tokn(file.path(), ParseToknOptions::default()),
        Err(Error::UnsupportedCodec(1))
    ));
}

#[test]
fn a_compressed_directory_frame_is_refused() {
    let file = TestFile::new("compressed_directory");
    write_file(file.path(), 10);
    let mut bytes = file.read_bytes();
    let frame_start = get_directory_offset(&bytes);
    bytes[frame_start + FRAME_CODEC_FIELD] = 1;
    seal_frame(&mut bytes, frame_start);
    file.write_bytes(&bytes);
    assert!(matches!(
        parse_tokn(file.path(), ParseToknOptions::default()),
        Err(Error::Incomplete)
    ));
}

#[test]
fn a_metadata_frame_that_claims_a_huge_size_is_refused() {
    let file = TestFile::new("huge_metadata");
    write_file_with_metadata(file.path(), 10, Some("text"));
    let mut bytes = file.read_bytes();
    let frame_start = get_first_metadata_frame(&bytes);
    put_u64(&mut bytes, frame_start + FRAME_RAW_SIZE_FIELD, 1 << 50);
    seal_frame(&mut bytes, frame_start);
    file.write_bytes(&bytes);
    let reader = parse_tokn(file.path(), ParseToknOptions::default()).unwrap();
    assert!(matches!(reader.read_metadata(0), Err(Error::Damaged(_))));
}

#[test]
fn a_metadata_frame_with_another_row_count_is_refused() {
    let file = TestFile::new("metadata_row_count");
    write_file_with_metadata(file.path(), 10, Some("text"));
    let mut bytes = file.read_bytes();
    let frame_start = get_first_metadata_frame(&bytes);
    put_u32(&mut bytes, frame_start + FRAME_ROW_COUNT_FIELD, 9);
    seal_frame(&mut bytes, frame_start);
    file.write_bytes(&bytes);
    let reader = parse_tokn(file.path(), ParseToknOptions::default()).unwrap();
    assert!(matches!(reader.read_metadata(0), Err(Error::Damaged(_))));
}
