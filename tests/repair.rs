use std::ops::Range;
use std::path::{Path, PathBuf};

use tokn::{
    AppendToknOptions, Error, ParseToknOptions, Reader, RepairToknOptions, Tokenizer,
    WriteToknOptions, append_tokn, parse_tokn, repair_tokn, write_tokn,
};

const HEADER_SIZE: usize = 128;
const FRAME_HEADER_SIZE: usize = 48;
const FRAME_CHECKSUM_OFFSET: usize = 44;
const TOKENIZER_KIND: u8 = 1;
const ROWS_KIND: u8 = 2;
const METADATA_KIND: u8 = 3;
const DIRECTORY_KIND: u8 = 4;
const FIRST_WRITE_ROW_COUNT: usize = 700;
const ROW_COUNT: usize = 1200;

struct TestFile {
    path: PathBuf,
}

impl TestFile {
    fn new(name: &str) -> Self {
        let file_name = format!("tokn_repair_{}_{}.tokn", std::process::id(), name);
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

#[derive(Clone)]
struct TestRow {
    input: Vec<u16>,
    output: Vec<u16>,
    metadata: Option<String>,
}

fn make_rows() -> Vec<TestRow> {
    let mut state = 97u64;
    let mut next_number = move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    (0..ROW_COUNT)
        .map(|index| {
            let input_length = next_number() % 150;
            let output_length = next_number() % 150;
            TestRow {
                input: (0..input_length)
                    .map(|_| next_number() as u8 as u16)
                    .collect(),
                output: (0..output_length)
                    .map(|_| next_number() as u8 as u16)
                    .collect(),
                metadata: (index % 3 != 0).then(|| format!("row {index} licence MIT")),
            }
        })
        .collect()
}

fn small_blocks() -> WriteToknOptions {
    WriteToknOptions {
        block_size_limit: 4096,
        ..WriteToknOptions::default()
    }
}

fn write_rows(path: &Path, rows: &[TestRow]) {
    let tokenizer = Tokenizer::new().to_bytes();
    let mut writer = write_tokn(path, &tokenizer, small_blocks()).unwrap();
    for row in rows {
        writer
            .add_row(&row.input, &row.output, row.metadata.as_deref())
            .unwrap();
    }
    writer.finish().unwrap();
}

fn append_rows(path: &Path, rows: &[TestRow]) {
    let mut appender = append_tokn(path, AppendToknOptions::default()).unwrap();
    for row in rows {
        appender
            .add_row(&row.input, &row.output, row.metadata.as_deref())
            .unwrap();
    }
    appender.finish().unwrap();
}

struct FrameInfo {
    offset: usize,
    kind: u8,
    first_row: usize,
    row_count: usize,
}

fn get_u64(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

fn get_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_le_bytes(bytes[offset..offset + 4].try_into().unwrap())
}

fn find_frames(file_bytes: &[u8]) -> Vec<FrameInfo> {
    let mut frames = Vec::new();
    let mut offset = HEADER_SIZE;
    while file_bytes[offset + 4] != DIRECTORY_KIND {
        frames.push(FrameInfo {
            offset,
            kind: file_bytes[offset + 4],
            first_row: get_u64(file_bytes, offset + 24) as usize,
            row_count: get_u32(file_bytes, offset + 32) as usize,
        });
        offset += FRAME_HEADER_SIZE + get_u64(file_bytes, offset + 8) as usize;
    }
    frames
}

fn find_appended_frame(file_bytes: &[u8], kind: u8, position: usize) -> FrameInfo {
    find_frames(file_bytes)
        .into_iter()
        .filter(|frame| frame.kind == kind && frame.first_row >= FIRST_WRITE_ROW_COUNT)
        .nth(position)
        .unwrap()
}

fn damage_payload(file_bytes: &mut [u8], frame: &FrameInfo) {
    file_bytes[frame.offset + FRAME_HEADER_SIZE + 1] ^= 0x01;
}

fn change_frame_header(file_bytes: &mut [u8], frame: &FrameInfo, field: usize, value: u8) {
    file_bytes[frame.offset + field] = value;
    let header = &file_bytes[frame.offset..frame.offset + FRAME_CHECKSUM_OFFSET];
    let checksum = crc32fast::hash(header).to_le_bytes();
    let checksum_offset = frame.offset + FRAME_CHECKSUM_OFFSET;
    file_bytes[checksum_offset..checksum_offset + 4].copy_from_slice(&checksum);
}

fn make_metadata_frame(first_row: usize, row_count: usize) -> Vec<u8> {
    let payload = vec![0xFF; row_count * 4];
    let payload_size = payload.len() as u64;
    let mut frame = vec![0u8; FRAME_HEADER_SIZE];
    frame[..4].copy_from_slice(b"tknf");
    frame[4] = METADATA_KIND;
    frame[8..16].copy_from_slice(&payload_size.to_le_bytes());
    frame[16..24].copy_from_slice(&payload_size.to_le_bytes());
    frame[24..32].copy_from_slice(&(first_row as u64).to_le_bytes());
    frame[32..36].copy_from_slice(&(row_count as u32).to_le_bytes());
    frame[40..44].copy_from_slice(&crc32fast::hash(&payload).to_le_bytes());
    let header_checksum = crc32fast::hash(&frame[..FRAME_CHECKSUM_OFFSET]);
    frame[FRAME_CHECKSUM_OFFSET..].copy_from_slice(&header_checksum.to_le_bytes());
    frame.extend_from_slice(&payload);
    frame
}

struct CutAppend {
    file: TestFile,
    rows: Vec<TestRow>,
    bytes: Vec<u8>,
}

fn make_cut_append(name: &str) -> CutAppend {
    let file = TestFile::new(name);
    let rows = make_rows();
    write_rows(file.path(), &rows[..FIRST_WRITE_ROW_COUNT]);
    let header_before_append = file.read_bytes()[..HEADER_SIZE].to_vec();
    append_rows(file.path(), &rows[FIRST_WRITE_ROW_COUNT..]);
    let mut bytes = file.read_bytes();
    bytes[..HEADER_SIZE].copy_from_slice(&header_before_append);
    bytes.truncate(bytes.len() - 100);
    CutAppend { file, rows, bytes }
}

fn repair_and_parse(file: &TestFile, file_bytes: &[u8]) -> Reader {
    file.write_bytes(file_bytes);
    repair_tokn(file.path(), RepairToknOptions::default()).unwrap();
    parse_tokn(file.path(), ParseToknOptions::default()).unwrap()
}

fn check_rows(reader: &Reader, rows: &[TestRow]) {
    assert_eq!(reader.row_count(), rows.len() as u64);
    for block_index in 0..reader.block_count() {
        let block = reader.read_block(block_index).unwrap();
        for row_in_block in 0..block.row_count() {
            let row = &rows[block.first_row() as usize + row_in_block];
            assert_eq!(block.get_input(row_in_block), row.input);
            assert_eq!(block.get_output(row_in_block), row.output);
        }
    }
}

fn check_metadata(reader: &Reader, rows: &[TestRow], rows_without_metadata: Range<usize>) {
    for (row_index, row) in rows.iter().enumerate() {
        let expected = if rows_without_metadata.contains(&row_index) {
            None
        } else {
            row.metadata.clone()
        };
        assert_eq!(reader.read_metadata(row_index as u64).unwrap(), expected);
    }
}

#[test]
fn a_damaged_block_in_a_complete_file_is_left_unchanged() {
    let file = TestFile::new("complete");
    let rows = make_rows();
    write_rows(file.path(), &rows);
    let mut damaged_bytes = file.read_bytes();
    let rows_frames: Vec<FrameInfo> = find_frames(&damaged_bytes)
        .into_iter()
        .filter(|frame| frame.kind == ROWS_KIND)
        .collect();
    damage_payload(&mut damaged_bytes, &rows_frames[1]);
    file.write_bytes(&damaged_bytes);

    repair_tokn(file.path(), RepairToknOptions::default()).unwrap();

    assert_eq!(file.read_bytes(), damaged_bytes);
    let reader = parse_tokn(file.path(), ParseToknOptions::default()).unwrap();
    assert_eq!(reader.row_count(), ROW_COUNT as u64);
    assert!(matches!(reader.read_block(1), Err(Error::ChecksumMismatch)));
    assert!(reader.read_block(rows_frames.len() - 1).is_ok());
}

#[test]
fn rows_after_a_damaged_metadata_frame_are_kept() {
    let cut = make_cut_append("damaged_metadata");
    let mut file_bytes = cut.bytes.clone();
    let metadata_frame = find_frames(&file_bytes)
        .into_iter()
        .find(|frame| frame.kind == METADATA_KIND)
        .unwrap();
    damage_payload(&mut file_bytes, &metadata_frame);

    let reader = repair_and_parse(&cut.file, &file_bytes);

    check_rows(&reader, &cut.rows);
    let lost_rows = metadata_frame.first_row..metadata_frame.first_row + metadata_frame.row_count;
    check_metadata(&reader, &cut.rows, lost_rows);
}

#[test]
fn metadata_after_a_damaged_rows_frame_is_kept() {
    let cut = make_cut_append("damaged_rows");
    let mut file_bytes = cut.bytes.clone();
    let rows_frame = find_appended_frame(&file_bytes, ROWS_KIND, 1);
    damage_payload(&mut file_bytes, &rows_frame);

    let reader = repair_and_parse(&cut.file, &file_bytes);

    let kept_rows = &cut.rows[..rows_frame.first_row];
    check_rows(&reader, kept_rows);
    check_metadata(&reader, kept_rows, 0..0);
}

#[test]
fn a_rows_frame_with_an_unknown_element_width_is_not_kept() {
    let cut = make_cut_append("element_width");
    let mut file_bytes = cut.bytes.clone();
    let rows_frame = find_appended_frame(&file_bytes, ROWS_KIND, 1);
    change_frame_header(&mut file_bytes, &rows_frame, 5, 4);

    let reader = repair_and_parse(&cut.file, &file_bytes);

    let kept_rows = &cut.rows[..rows_frame.first_row];
    check_rows(&reader, kept_rows);
    check_metadata(&reader, kept_rows, 0..0);
}

#[test]
fn a_metadata_frame_with_an_unknown_codec_is_not_kept() {
    let cut = make_cut_append("metadata_codec");
    let mut file_bytes = cut.bytes.clone();
    let metadata_frame = find_appended_frame(&file_bytes, METADATA_KIND, 0);
    change_frame_header(&mut file_bytes, &metadata_frame, 6, 7);

    let reader = repair_and_parse(&cut.file, &file_bytes);

    check_rows(&reader, &cut.rows);
    let lost_rows = metadata_frame.first_row..metadata_frame.first_row + metadata_frame.row_count;
    check_metadata(&reader, &cut.rows, lost_rows);
}

#[test]
fn a_metadata_frame_that_does_not_fit_its_block_is_not_kept() {
    let cut = make_cut_append("metadata_row_count");
    let mut file_bytes = cut.bytes.clone();
    let metadata_frame = find_appended_frame(&file_bytes, METADATA_KIND, 0);
    let smaller_row_count = (metadata_frame.row_count - 1) as u8;
    change_frame_header(&mut file_bytes, &metadata_frame, 32, smaller_row_count);

    let reader = repair_and_parse(&cut.file, &file_bytes);

    check_rows(&reader, &cut.rows);
    let lost_rows = metadata_frame.first_row..metadata_frame.first_row + metadata_frame.row_count;
    check_metadata(&reader, &cut.rows, lost_rows);
}

#[test]
fn a_metadata_frame_that_covers_two_blocks_is_not_kept() {
    let cut = make_cut_append("metadata_of_two_blocks");
    let mut file_bytes = cut.bytes.clone();
    let first_block = find_appended_frame(&file_bytes, ROWS_KIND, 0);
    let second_block = find_appended_frame(&file_bytes, ROWS_KIND, 1);
    let first_metadata = find_appended_frame(&file_bytes, METADATA_KIND, 0);
    let row_count = first_block.row_count + second_block.row_count;
    file_bytes.truncate(first_metadata.offset);
    file_bytes.extend(make_metadata_frame(first_block.first_row, row_count));

    let reader = repair_and_parse(&cut.file, &file_bytes);

    check_rows(&reader, &cut.rows);
    check_metadata(&reader, &cut.rows, FIRST_WRITE_ROW_COUNT..ROW_COUNT);
}

#[test]
fn a_complete_file_with_a_damaged_tokenizer_is_refused_and_left_unchanged() {
    let file = TestFile::new("damaged_tokenizer");
    write_rows(file.path(), &make_rows());
    let mut damaged_bytes = file.read_bytes();
    let tokenizer_frame = find_frames(&damaged_bytes)
        .into_iter()
        .find(|frame| frame.kind == TOKENIZER_KIND)
        .unwrap();
    damage_payload(&mut damaged_bytes, &tokenizer_frame);
    file.write_bytes(&damaged_bytes);

    let result = repair_tokn(file.path(), RepairToknOptions::default());

    assert!(matches!(result, Err(Error::ChecksumMismatch)));
    assert_eq!(file.read_bytes(), damaged_bytes);
}
