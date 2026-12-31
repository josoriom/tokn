#![allow(clippy::needless_update)]

use std::path::{Path, PathBuf};
use std::sync::LazyLock;

use tokn::{
    AppendToknOptions, Error, ParseToknOptions, Reader, RepairToknOptions, Tokenizer,
    TrainTokenizerOptions, WriteToknOptions, append_tokn, parse_tokn, repair_tokn, write_tokn,
};

const HEADER_SIZE: usize = 128;
const FRAME_HEADER_SIZE: usize = 48;
const DIRECTORY_OFFSET_FIELD: usize = 32;
const BYTE_TOKEN_COUNT: usize = 256;
const MAX_TOKEN_COUNT: usize = 65_536;

static FULL_TOKENIZER_BYTES: LazyLock<Vec<u8>> =
    LazyLock::new(|| make_tokenizer(MAX_TOKEN_COUNT).to_bytes());

fn make_tokenizer(token_count: usize) -> Tokenizer {
    let mut tokenizer = Tokenizer::new();
    for id in BYTE_TOKEN_COUNT..token_count {
        tokenizer.add_token(&(id as u16).to_le_bytes()).unwrap();
    }
    tokenizer
}

fn full_tokenizer() -> &'static [u8] {
    &FULL_TOKENIZER_BYTES
}

struct TestFile {
    path: PathBuf,
}

impl TestFile {
    fn new(name: &str) -> Self {
        let file_name = format!("tokn_{}_{}.tokn", std::process::id(), name);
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

struct RandomNumbers {
    state: u64,
}

impl RandomNumbers {
    fn new(seed: u64) -> Self {
        Self { state: seed }
    }

    fn next(&mut self) -> u64 {
        self.state ^= self.state << 13;
        self.state ^= self.state >> 7;
        self.state ^= self.state << 17;
        self.state
    }

    fn next_below(&mut self, limit: u64) -> u64 {
        self.next() % limit
    }

    fn next_tokens(&mut self, max_length: u64) -> Vec<u16> {
        let length = self.next_below(max_length + 1);
        (0..length).map(|_| self.next() as u16).collect()
    }
}

#[derive(Clone, Debug, PartialEq)]
struct TestRow {
    input: Vec<u16>,
    output: Vec<u16>,
    metadata: Option<String>,
}

fn make_rows(seed: u64, row_count: usize, max_length: u64) -> Vec<TestRow> {
    let mut random = RandomNumbers::new(seed);
    (0..row_count)
        .map(|_| TestRow {
            input: random.next_tokens(max_length),
            output: random.next_tokens(max_length),
            metadata: None,
        })
        .collect()
}

fn keep_ids_below(rows: &mut [TestRow], token_count: u16) {
    for row in rows.iter_mut() {
        for id in row.input.iter_mut().chain(row.output.iter_mut()) {
            *id %= token_count;
        }
    }
}

fn add_metadata_to_some_rows(rows: &mut [TestRow]) {
    for (index, row) in rows.iter_mut().enumerate() {
        if index % 3 != 0 {
            row.metadata = Some(format!("commit {index} licence MIT ñ 日本"));
        }
    }
}

fn small_blocks() -> WriteToknOptions {
    WriteToknOptions {
        block_size_limit: 4096,
        ..WriteToknOptions::default()
    }
}

fn write_file(path: &Path, tokenizer: &[u8], rows: &[TestRow], options: WriteToknOptions) {
    let mut writer = write_tokn(path, tokenizer, options).unwrap();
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

fn check_all_rows(reader: &Reader, rows: &[TestRow]) {
    assert_eq!(reader.row_count(), rows.len() as u64);
    let mut row_index = 0usize;
    for block_index in 0..reader.block_count() {
        let block = reader.read_block(block_index).unwrap();
        assert_eq!(block.first_row(), row_index as u64);
        for row_in_block in 0..block.row_count() {
            assert_eq!(block.get_input(row_in_block), rows[row_index].input);
            assert_eq!(block.get_output(row_in_block), rows[row_index].output);
            row_index += 1;
        }
    }
    assert_eq!(row_index, rows.len());
}

fn check_all_metadata(reader: &Reader, rows: &[TestRow]) {
    for (row_index, row) in rows.iter().enumerate() {
        assert_eq!(
            reader.read_metadata(row_index as u64).unwrap(),
            row.metadata
        );
    }
}

fn get_directory_offset(file_bytes: &[u8]) -> usize {
    let field = &file_bytes[DIRECTORY_OFFSET_FIELD..DIRECTORY_OFFSET_FIELD + 8];
    u64::from_le_bytes(field.try_into().unwrap()) as usize
}

#[test]
fn round_trip_of_many_rows_is_exact() {
    let file = TestFile::new("round_trip");
    let rows = make_rows(11, 6000, 700);
    write_file(
        file.path(),
        full_tokenizer(),
        &rows,
        WriteToknOptions::default(),
    );
    let reader = parse_tokn(file.path(), ParseToknOptions::default()).unwrap();
    assert!(reader.block_count() > 2);
    assert_eq!(reader.get_tokenizer(), full_tokenizer());
    check_all_rows(&reader, &rows);
}

#[test]
fn single_rows_are_read_in_any_order() {
    let file = TestFile::new("random_access");
    let rows = make_rows(23, 3000, 300);
    write_file(file.path(), full_tokenizer(), &rows, small_blocks());
    let reader = parse_tokn(file.path(), ParseToknOptions::default()).unwrap();
    let mut random = RandomNumbers::new(99);
    for _ in 0..500 {
        let row_index = random.next_below(rows.len() as u64);
        let row = reader.read_row(row_index).unwrap();
        let expected = &rows[row_index as usize];
        assert_eq!(row.input, expected.input);
        assert_eq!(row.output, expected.output);
        assert_eq!(
            reader.get_input_length(row_index).unwrap(),
            expected.input.len()
        );
        assert_eq!(
            reader.get_output_length(row_index).unwrap(),
            expected.output.len()
        );
    }
    assert!(matches!(
        reader.read_row(rows.len() as u64),
        Err(Error::RowOutOfRange(_))
    ));
    assert!(matches!(
        reader.read_block(reader.block_count()),
        Err(Error::BlockOutOfRange(_))
    ));
}

#[test]
fn rows_are_never_split_and_blocks_close_at_the_limit() {
    let file = TestFile::new("block_limit");
    let rows = make_rows(31, 2000, 200);
    let options = small_blocks();
    write_file(file.path(), full_tokenizer(), &rows, options.clone());
    let reader = parse_tokn(file.path(), ParseToknOptions::default()).unwrap();
    assert_eq!(reader.block_size_limit(), options.block_size_limit);
    let last_block = reader.block_count() - 1;
    for block_index in 0..reader.block_count() {
        let block = reader.read_block(block_index).unwrap();
        let raw_size = (block.token_count() * 2 + block.row_count() * 8) as u64;
        let last_row = block.row_count() - 1;
        let last_row_tokens = block.get_input(last_row).len() + block.get_output(last_row).len();
        let size_before_last_row = raw_size - (last_row_tokens * 2 + 8) as u64;
        assert!(size_before_last_row < options.block_size_limit);
        if block_index != last_block {
            assert!(raw_size >= options.block_size_limit);
        }
    }
    check_all_rows(&reader, &rows);
}

#[test]
fn a_row_bigger_than_the_block_limit_gets_its_own_block() {
    let file = TestFile::new("big_rows");
    let mut rows = make_rows(47, 12, 10);
    let mut random = RandomNumbers::new(5);
    for row in rows.iter_mut() {
        row.input = (0..20_000).map(|_| random.next() as u16).collect();
    }
    write_file(file.path(), full_tokenizer(), &rows, small_blocks());
    let reader = parse_tokn(file.path(), ParseToknOptions::default()).unwrap();
    assert_eq!(reader.block_count(), rows.len());
    check_all_rows(&reader, &rows);
    assert_eq!(reader.read_row(7).unwrap().input, rows[7].input);
}

#[test]
fn empty_input_or_output_is_kept() {
    let file = TestFile::new("empty_sides");
    let rows = vec![
        TestRow {
            input: vec![],
            output: vec![1, 2, 3],
            metadata: None,
        },
        TestRow {
            input: vec![4, 5],
            output: vec![],
            metadata: None,
        },
        TestRow {
            input: vec![],
            output: vec![],
            metadata: None,
        },
        TestRow {
            input: vec![65535, 0],
            output: vec![0, 65535],
            metadata: None,
        },
    ];
    write_file(
        file.path(),
        full_tokenizer(),
        &rows,
        WriteToknOptions::default(),
    );
    let reader = parse_tokn(file.path(), ParseToknOptions::default()).unwrap();
    check_all_rows(&reader, &rows);
    for (row_index, expected) in rows.iter().enumerate() {
        let row = reader.read_row(row_index as u64).unwrap();
        assert_eq!(row.input, expected.input);
        assert_eq!(row.output, expected.output);
    }
}

#[test]
fn a_file_with_no_rows_is_valid() {
    let file = TestFile::new("no_rows");
    let tokenizer = Tokenizer::new().to_bytes();
    write_file(file.path(), &tokenizer, &[], WriteToknOptions::default());
    let reader = parse_tokn(file.path(), ParseToknOptions::default()).unwrap();
    assert_eq!(reader.row_count(), 0);
    assert_eq!(reader.block_count(), 0);
    assert_eq!(reader.get_tokenizer(), tokenizer);
    assert!(matches!(reader.read_row(0), Err(Error::RowOutOfRange(0))));
}

#[test]
fn append_then_read_all() {
    let file = TestFile::new("append");
    let mut rows = make_rows(53, 1500, 250);
    keep_ids_below(&mut rows[..1100], 300);
    keep_ids_below(&mut rows[1100..], 400);
    add_metadata_to_some_rows(&mut rows);
    let first_tokenizer = make_tokenizer(300).to_bytes();
    let second_tokenizer = make_tokenizer(400).to_bytes();
    write_file(file.path(), &first_tokenizer, &rows[..600], small_blocks());
    append_rows(file.path(), &rows[600..1100]);
    let reader = parse_tokn(file.path(), ParseToknOptions::default()).unwrap();
    check_all_rows(&reader, &rows[..1100]);
    assert_eq!(reader.get_tokenizer(), first_tokenizer);
    drop(reader);

    let mut appender = append_tokn(file.path(), AppendToknOptions::default()).unwrap();
    assert!(matches!(
        appender.add_row(&[399], &[], None),
        Err(Error::UnknownTokenId(399))
    ));
    appender.set_tokenizer(&second_tokenizer).unwrap();
    for row in &rows[1100..] {
        appender
            .add_row(&row.input, &row.output, row.metadata.as_deref())
            .unwrap();
    }
    appender.finish().unwrap();

    let reader = parse_tokn(file.path(), ParseToknOptions::default()).unwrap();
    assert_eq!(reader.get_tokenizer(), second_tokenizer);
    assert_eq!(reader.block_size_limit(), small_blocks().block_size_limit);
    check_all_rows(&reader, &rows);
    check_all_metadata(&reader, &rows);
}

#[test]
fn append_of_no_rows_changes_nothing() {
    let file = TestFile::new("append_nothing");
    let rows = make_rows(59, 300, 100);
    write_file(file.path(), full_tokenizer(), &rows, small_blocks());
    let bytes_before = file.read_bytes();
    append_rows(file.path(), &[]);
    assert_eq!(file.read_bytes(), bytes_before);
}

#[test]
fn metadata_present_and_absent() {
    let file = TestFile::new("metadata");
    let mut rows = make_rows(61, 900, 120);
    add_metadata_to_some_rows(&mut rows);
    rows[1].metadata = Some(String::new());
    for row in rows[300..600].iter_mut() {
        row.metadata = None;
    }
    write_file(file.path(), full_tokenizer(), &rows, small_blocks());
    let reader = parse_tokn(file.path(), ParseToknOptions::default()).unwrap();
    check_all_rows(&reader, &rows);
    check_all_metadata(&reader, &rows);
    assert!(matches!(
        reader.read_metadata(rows.len() as u64),
        Err(Error::RowOutOfRange(_))
    ));
}

#[test]
fn a_file_without_metadata_stores_none() {
    let with_metadata = TestFile::new("with_metadata");
    let without_metadata = TestFile::new("without_metadata");
    let mut rows = make_rows(67, 400, 80);
    write_file(
        without_metadata.path(),
        full_tokenizer(),
        &rows,
        small_blocks(),
    );
    let reader = parse_tokn(without_metadata.path(), ParseToknOptions::default()).unwrap();
    check_all_metadata(&reader, &rows);

    add_metadata_to_some_rows(&mut rows);
    write_file(
        with_metadata.path(),
        full_tokenizer(),
        &rows,
        small_blocks(),
    );
    assert!(with_metadata.read_bytes().len() > without_metadata.read_bytes().len());
}

#[test]
fn a_corrupted_block_is_detected() {
    let file = TestFile::new("corrupted_block");
    let rows = make_rows(71, 200, 400);
    write_file(
        file.path(),
        full_tokenizer(),
        &rows,
        WriteToknOptions::default(),
    );
    let reader = parse_tokn(file.path(), ParseToknOptions::default()).unwrap();
    assert_eq!(reader.block_count(), 1);
    drop(reader);

    let mut file_bytes = file.read_bytes();
    let first_payload_byte =
        HEADER_SIZE + FRAME_HEADER_SIZE + full_tokenizer().len() + FRAME_HEADER_SIZE;
    let middle_of_block = (first_payload_byte + get_directory_offset(&file_bytes)) / 2;
    file_bytes[middle_of_block] ^= 0x01;
    file.write_bytes(&file_bytes);

    let reader = parse_tokn(file.path(), ParseToknOptions::default()).unwrap();
    assert!(matches!(reader.read_row(0), Err(Error::ChecksumMismatch)));
    assert!(matches!(reader.read_block(0), Err(Error::ChecksumMismatch)));
}

#[test]
fn a_corrupted_block_header_is_detected() {
    let file = TestFile::new("corrupted_block_header");
    let rows = make_rows(73, 50, 40);
    write_file(
        file.path(),
        full_tokenizer(),
        &rows,
        WriteToknOptions::default(),
    );
    let mut file_bytes = file.read_bytes();
    let row_count_field = HEADER_SIZE + FRAME_HEADER_SIZE + full_tokenizer().len() + 32;
    file_bytes[row_count_field] ^= 0x01;
    file.write_bytes(&file_bytes);
    let reader = parse_tokn(file.path(), ParseToknOptions::default()).unwrap();
    assert!(matches!(reader.read_row(0), Err(Error::ChecksumMismatch)));
}

#[test]
fn a_corrupted_directory_or_header_is_detected() {
    let file = TestFile::new("corrupted_directory");
    let rows = make_rows(79, 500, 60);
    write_file(file.path(), full_tokenizer(), &rows, small_blocks());
    let good_bytes = file.read_bytes();

    let mut bad_directory = good_bytes.clone();
    let last_byte = bad_directory.len() - 1;
    bad_directory[last_byte] ^= 0x80;
    file.write_bytes(&bad_directory);
    assert!(matches!(
        parse_tokn(file.path(), ParseToknOptions::default()),
        Err(Error::Incomplete)
    ));

    let mut bad_header = good_bytes.clone();
    bad_header[40] ^= 0x01;
    file.write_bytes(&bad_header);
    assert!(matches!(
        parse_tokn(file.path(), ParseToknOptions::default()),
        Err(Error::Incomplete)
    ));

    let mut bad_magic = good_bytes.clone();
    bad_magic[0] = b'X';
    file.write_bytes(&bad_magic);
    assert!(matches!(
        parse_tokn(file.path(), ParseToknOptions::default()),
        Err(Error::NotATokenFile)
    ));

    file.write_bytes(&bad_directory);
    repair_tokn(file.path(), RepairToknOptions::default()).unwrap();
    assert_eq!(file.read_bytes(), good_bytes);
}

#[test]
fn an_append_cut_by_a_crash_is_repaired() {
    let file = TestFile::new("crash");
    let mut rows = make_rows(83, 1200, 150);
    add_metadata_to_some_rows(&mut rows);
    write_file(file.path(), full_tokenizer(), &rows[..700], small_blocks());
    let bytes_before_append = file.read_bytes();
    let old_directory_offset = get_directory_offset(&bytes_before_append);
    append_rows(file.path(), &rows[700..]);
    let bytes_after_append = file.read_bytes();

    let mut crash_in_new_directory = bytes_after_append.clone();
    crash_in_new_directory[..HEADER_SIZE].copy_from_slice(&bytes_before_append[..HEADER_SIZE]);
    crash_in_new_directory.truncate(bytes_after_append.len() - 100);
    file.write_bytes(&crash_in_new_directory);
    assert!(matches!(
        parse_tokn(file.path(), ParseToknOptions::default()),
        Err(Error::Incomplete)
    ));
    assert!(matches!(
        append_tokn(file.path(), AppendToknOptions::default()),
        Err(Error::Incomplete)
    ));
    repair_tokn(file.path(), RepairToknOptions::default()).unwrap();
    assert_eq!(file.read_bytes(), bytes_after_append);

    let mut crash_in_first_new_block = crash_in_new_directory.clone();
    crash_in_first_new_block.truncate(old_directory_offset + 60);
    crash_in_first_new_block.extend_from_slice(&[0xAB; 500]);
    file.write_bytes(&crash_in_first_new_block);
    assert!(matches!(
        parse_tokn(file.path(), ParseToknOptions::default()),
        Err(Error::Incomplete)
    ));
    repair_tokn(file.path(), RepairToknOptions::default()).unwrap();
    let reader = parse_tokn(file.path(), ParseToknOptions::default()).unwrap();
    check_all_rows(&reader, &rows[..700]);
    check_all_metadata(&reader, &rows[..700]);
    drop(reader);

    append_rows(file.path(), &rows[700..]);
    let reader = parse_tokn(file.path(), ParseToknOptions::default()).unwrap();
    check_all_rows(&reader, &rows);
    check_all_metadata(&reader, &rows);
}

#[test]
fn text_comes_back_exact_through_the_tokenizer_and_the_file() {
    let texts = [
        (
            "write a mean function ñ 日本",
            "fn mean(values: &[f64]) -> f64 {\n\tvalues.iter().sum::<f64>() / values.len() as f64\n}\n",
        ),
        (
            "",
            "def mean(values):\n    return sum(values) / len(values)\n",
        ),
        ("empty output <|end|> 🙂", ""),
    ];
    let mut tokenizer = Tokenizer::new();
    let training_texts: Vec<&str> = texts
        .iter()
        .flat_map(|(input, output)| [*input, *output])
        .collect();
    tokenizer
        .train(
            &training_texts,
            TrainTokenizerOptions {
                token_count: 300,
                ..Default::default()
            },
        )
        .unwrap();
    let test_file = TestFile::new("text_round_trip");
    let mut writer = write_tokn(
        test_file.path(),
        &tokenizer.to_bytes(),
        WriteToknOptions::default(),
    )
    .unwrap();
    for (input, output) in texts {
        writer
            .add_row(
                &tokenizer.encode_plain(input),
                &tokenizer.encode_plain(output),
                None,
            )
            .unwrap();
    }
    writer.finish().unwrap();
    let reader = parse_tokn(test_file.path(), ParseToknOptions::default()).unwrap();
    let stored_tokenizer = Tokenizer::from_bytes(reader.get_tokenizer()).unwrap();
    for (row_index, (input, output)) in texts.iter().enumerate() {
        let row = reader.read_row(row_index as u64).unwrap();
        assert_eq!(stored_tokenizer.decode(&row.input).unwrap(), *input);
        assert_eq!(stored_tokenizer.decode(&row.output).unwrap(), *output);
    }
}

#[test]
fn reading_the_metadata_of_every_row_of_a_big_block_is_fast() {
    let file = TestFile::new("metadata_speed");
    let row_count = 50_000u64;
    let tokenizer = Tokenizer::new().to_bytes();
    let options = WriteToknOptions {
        compression_level: 1,
        ..WriteToknOptions::default()
    };
    let mut writer = write_tokn(file.path(), &tokenizer, options).unwrap();
    for row_index in 0..row_count {
        let metadata = format!("commit {row_index}");
        writer.add_row(&[1, 2, 3], &[4], Some(&metadata)).unwrap();
    }
    writer.finish().unwrap();
    let reader = parse_tokn(file.path(), ParseToknOptions::default()).unwrap();
    assert_eq!(reader.block_count(), 1);
    let start = std::time::Instant::now();
    for row_index in 0..row_count {
        let metadata = reader.read_metadata(row_index).unwrap();
        assert_eq!(metadata, Some(format!("commit {row_index}")));
    }
    assert!(start.elapsed() < std::time::Duration::from_secs(5));
}

#[test]
fn a_rows_frame_that_claims_a_huge_size_is_refused_before_memory_is_taken() {
    let file = TestFile::new("huge_raw_size");
    let rows = make_rows(89, 50, 40);
    write_file(
        file.path(),
        full_tokenizer(),
        &rows,
        WriteToknOptions::default(),
    );
    let mut file_bytes = file.read_bytes();
    let frame_start = HEADER_SIZE + FRAME_HEADER_SIZE + full_tokenizer().len();
    let raw_size_field = frame_start + 16;
    let checksum_field = frame_start + 44;
    file_bytes[raw_size_field..raw_size_field + 8].copy_from_slice(&(1u64 << 62).to_le_bytes());
    let checksum = crc32fast::hash(&file_bytes[frame_start..checksum_field]);
    file_bytes[checksum_field..checksum_field + 4].copy_from_slice(&checksum.to_le_bytes());
    file.write_bytes(&file_bytes);
    let reader = parse_tokn(file.path(), ParseToknOptions::default()).unwrap();
    assert!(matches!(reader.read_row(0), Err(Error::Damaged(_))));
    assert!(matches!(reader.read_block(0), Err(Error::Damaged(_))));
}
