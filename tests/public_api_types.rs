#![allow(clippy::needless_update)]

use std::fmt::Debug;
use std::path::{Path, PathBuf};

use tokn::{
    AppendToknOptions, Appender, Batch, Block, DEFAULT_BLOCK_SIZE_LIMIT,
    DEFAULT_CACHED_BLOCK_COUNT, DEFAULT_COMPRESSION_LEVEL, DEFAULT_MEMORY_BUDGET,
    DEFAULT_TOKEN_COUNT, Error, MAX_TOKEN_COUNT, ParseToknOptions, ReadTrainingOptions, Reader,
    RepairToknOptions, Result, Row, Tokenizer, TokenizerError, TrainTokenizerOptions,
    TrainingReader, TrainingRow, WriteToknOptions, Writer, append_tokn, parse_tokn, read_training,
    repair_tokn, write_tokn,
};

type TokenizerResult<Value> = std::result::Result<Value, TokenizerError>;
type AnyError = Box<dyn std::error::Error + Send + Sync>;
type AddRow<Target> = fn(&mut Target, &[u16], &[u16], Option<&str>) -> Result<()>;

const ROW_COUNT: u16 = 40;
const COMPRESSION_LEVEL_OFFSET: usize = 10;
const HEADER_CHECKSUM_OFFSET: usize = 124;

struct TestFile {
    path: PathBuf,
}

impl TestFile {
    fn with_rows(name: &str) -> Self {
        let file_name = format!("tokn_public_types_{}_{}.tokn", std::process::id(), name);
        let path = std::env::temp_dir().join(file_name);
        let options = WriteToknOptions {
            block_size_limit: 16,
            ..Default::default()
        };
        let mut writer = write_tokn(&path, &Tokenizer::new().to_bytes(), options).unwrap();
        for row_index in 0..ROW_COUNT {
            writer.add_row(&[row_index, 1, 2], &[3, 4], None).unwrap();
        }
        writer.finish().unwrap();
        Self { path }
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TestFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn is_send_and_sync<Value: Send + Sync>() {}

fn is_error<Value: std::error::Error + Send + Sync + 'static>() {}

fn is_data<Value: Clone + Debug + PartialEq + Eq>() {}

fn is_options<Value: Clone + Debug + Default + PartialEq + Send + Sync>() {}

fn is_handle<Value: Debug + Send + Sync>() {}

fn train_through_the_file_error(options: TrainTokenizerOptions) -> Result<()> {
    Tokenizer::new().train(&["text"], options)?;
    Ok(())
}

#[test]
fn file_function_signatures_never_change() {
    let _: fn(&'static Path, &[u8], WriteToknOptions) -> Result<Writer> = write_tokn;
    let _: fn(&'static str, &[u8], WriteToknOptions) -> Result<Writer> = write_tokn;
    let _: fn(String, &[u8], WriteToknOptions) -> Result<Writer> = write_tokn;
    let _: fn(PathBuf, &[u8], WriteToknOptions) -> Result<Writer> = write_tokn;
    let _: fn(&'static Path, ParseToknOptions) -> Result<Reader> = parse_tokn;
    let _: fn(String, ParseToknOptions) -> Result<Reader> = parse_tokn;
    let _: fn(PathBuf, ParseToknOptions) -> Result<Reader> = parse_tokn;
    let _: fn(&'static Path, AppendToknOptions) -> Result<Appender> = append_tokn;
    let _: fn(String, AppendToknOptions) -> Result<Appender> = append_tokn;
    let _: fn(PathBuf, AppendToknOptions) -> Result<Appender> = append_tokn;
    let _: fn(&'static Path, ReadTrainingOptions) -> Result<TrainingReader> = read_training;
    let _: fn(String, ReadTrainingOptions) -> Result<TrainingReader> = read_training;
    let _: fn(PathBuf, ReadTrainingOptions) -> Result<TrainingReader> = read_training;
    let _: fn(&'static Path, RepairToknOptions) -> Result<()> = repair_tokn;
    let _: fn(String, RepairToknOptions) -> Result<()> = repair_tokn;
    let _: fn(PathBuf, RepairToknOptions) -> Result<()> = repair_tokn;
}

#[test]
fn writer_and_appender_signatures_never_change() {
    let _: AddRow<Writer> = Writer::add_row;
    let _: fn(Writer) -> Result<()> = Writer::finish;
    let _: fn(&mut Appender, &[u8]) -> Result<()> = Appender::set_tokenizer;
    let _: AddRow<Appender> = Appender::add_row;
    let _: fn(Appender) -> Result<()> = Appender::finish;
}

#[test]
fn reader_and_block_signatures_never_change() {
    let _: fn(&Reader) -> u64 = Reader::row_count;
    let _: fn(&Reader) -> usize = Reader::block_count;
    let _: fn(&Reader) -> u64 = Reader::block_size_limit;
    let _: fn(&Reader) -> &[u8] = Reader::get_tokenizer;
    let _: fn(&Reader, u64) -> Result<usize> = Reader::get_input_length;
    let _: fn(&Reader, u64) -> Result<usize> = Reader::get_output_length;
    let _: fn(&Reader, u64) -> Result<usize> = Reader::find_block;
    let _: fn(&Reader, u64) -> Result<Row> = Reader::read_row;
    let _: fn(&Reader, usize) -> Result<Block> = Reader::read_block;
    let _: fn(&Reader, u64) -> Result<Option<String>> = Reader::read_metadata;

    let _: fn(&Block) -> u64 = Block::first_row;
    let _: fn(&Block) -> usize = Block::row_count;
    let _: fn(&Block) -> usize = Block::token_count;
    let _: fn(&Block, usize) -> &[u16] = Block::get_input;
    let _: fn(&Block, usize) -> &[u16] = Block::get_output;
    let _: fn(&Block, usize) -> Row = Block::get_row;
    let _: fn(Block) -> (Vec<u16>, Vec<usize>) = Block::into_tokens_and_bounds;
}

#[test]
fn training_reader_and_batch_signatures_never_change() {
    let _: fn(&TrainingReader) -> u64 = TrainingReader::row_count;
    let _: fn(&TrainingReader) -> usize = TrainingReader::block_count;
    let _: fn(&TrainingReader) -> &[u8] = TrainingReader::get_tokenizer;
    let _: fn(&TrainingReader) -> u64 = TrainingReader::epoch;
    let _: fn(&TrainingReader) -> usize = TrainingReader::memory_budget;
    let _: fn(&TrainingReader) -> usize = TrainingReader::memory_in_use;
    let _: fn(&TrainingReader) -> usize = TrainingReader::peak_memory_in_use;
    let _: fn(&mut TrainingReader) -> Result<Option<TrainingRow<'_>>> = TrainingReader::next_row;
    let _: fn(&mut TrainingReader, &mut Batch, usize) -> Result<()> = TrainingReader::fill_batch;
    let _: fn(&mut TrainingReader, usize) -> Result<Option<Batch>> = TrainingReader::next_batch;
    let _: fn(&mut TrainingReader) -> Result<()> = TrainingReader::start_next_epoch;

    let _: fn() -> Batch = Batch::new;
    let _: fn(&Batch) -> usize = Batch::row_count;
    let _: fn(&Batch) -> bool = Batch::is_empty;
    let _: fn(&Batch) -> usize = Batch::token_count;
    let _: fn(&Batch) -> &[u16] = Batch::tokens;
    let _: fn(&Batch) -> &[usize] = Batch::bounds;
    let _: fn(&Batch, usize) -> &[u16] = Batch::get_input;
    let _: fn(&Batch, usize) -> &[u16] = Batch::get_output;
    let _: fn(Batch) -> (Vec<u16>, Vec<usize>) = Batch::into_tokens_and_bounds;
}

#[test]
fn tokenizer_signatures_never_change() {
    let _: fn() -> Tokenizer = Tokenizer::new;
    let _: fn(&Tokenizer) -> usize = Tokenizer::token_count;
    let _: fn(&Tokenizer, u16) -> Option<&[u8]> = Tokenizer::get_token;
    let _: fn(&Tokenizer, &[u8]) -> Option<u16> = Tokenizer::find_token_id;
    let _: fn(&Tokenizer, u16) -> bool = Tokenizer::is_special;
    let _: fn(&mut Tokenizer, &[u8]) -> TokenizerResult<u16> = Tokenizer::add_token;
    let _: fn(&mut Tokenizer, &str) -> TokenizerResult<u16> = Tokenizer::add_special_token;
    let _: fn(&Tokenizer, &str) -> Vec<u16> = Tokenizer::encode;
    let _: fn(&Tokenizer, &str) -> Vec<u16> = Tokenizer::encode_plain;
    let _: fn(&Tokenizer, &[u16]) -> TokenizerResult<String> = Tokenizer::decode;
    let _: fn(&Tokenizer, &[u16]) -> TokenizerResult<Vec<u8>> = Tokenizer::decode_bytes;
    let _: fn(&Tokenizer) -> Vec<u8> = Tokenizer::to_bytes;
    let _: fn(&[u8]) -> TokenizerResult<Tokenizer> = Tokenizer::from_bytes;
    let _: fn(&Tokenizer, &Tokenizer) -> bool = Tokenizer::extends;
    let _: fn(&mut Tokenizer, &[String], TrainTokenizerOptions) -> TokenizerResult<()> =
        Tokenizer::train;
    let _: fn(&mut Tokenizer, &[&'static str], TrainTokenizerOptions) -> TokenizerResult<()> =
        Tokenizer::train;

    let texts: Vec<String> = vec!["abab abab".to_owned(), "abab".to_owned()];
    let mut tokenizer = Tokenizer::new();
    let options = TrainTokenizerOptions {
        token_count: 258,
        ..Default::default()
    };
    tokenizer.train(&texts, options).unwrap();
    assert_eq!(tokenizer.token_count(), 258);
}

#[test]
fn error_values_never_change() {
    let _: fn(std::io::Error) -> Error = Error::Io;
    let _: fn(u16) -> Error = Error::UnsupportedVersion;
    let _: fn(u8) -> Error = Error::UnsupportedElementWidth;
    let _: fn(u8) -> Error = Error::UnsupportedCodec;
    let _: fn(String) -> Error = Error::Damaged;
    let _: fn(u64) -> Error = Error::RowOutOfRange;
    let _: fn(usize) -> Error = Error::BlockOutOfRange;
    let _: fn(TokenizerError) -> Error = Error::InvalidTokenizer;
    let _: fn(u16) -> Error = Error::UnknownTokenId;
    let _: fn(String) -> Error = Error::InvalidOption;
    let _: fn(String) -> Error = Error::Compress;
    let _: fn(String) -> Error = Error::Decompress;
    let _: fn(u16) -> TokenizerError = TokenizerError::UnknownTokenId;
    let _: fn(String) -> TokenizerError = TokenizerError::InvalidBytes;
    let _: fn(String) -> TokenizerError = TokenizerError::InvalidOption;

    for error in [
        Error::Damaged("reason".to_owned()),
        Error::InvalidOption("reason".to_owned()),
        Error::Compress("reason".to_owned()),
        Error::Decompress("reason".to_owned()),
        Error::InvalidTokenizer(TokenizerError::InvalidBytes("reason".to_owned())),
        Error::InvalidTokenizer(TokenizerError::InvalidOption("reason".to_owned())),
    ] {
        assert!(error.to_string().ends_with("reason"));
    }
}

#[test]
fn errors_convert_as_before() {
    is_error::<Error>();
    is_error::<TokenizerError>();
    is_data::<TokenizerError>();

    let file_error: Error = std::io::Error::other("no file").into();
    assert!(matches!(file_error, Error::Io(_)));
    let tokenizer_error: Error = TokenizerError::EmptyToken.into();
    assert!(matches!(
        tokenizer_error,
        Error::InvalidTokenizer(TokenizerError::EmptyToken)
    ));
    let any_error: AnyError = Error::Incomplete.into();
    assert!(!any_error.to_string().is_empty());
    let any_tokenizer_error: AnyError = TokenizerError::EmptyToken.into();
    assert!(!any_tokenizer_error.to_string().is_empty());

    let too_many_tokens = TrainTokenizerOptions {
        token_count: MAX_TOKEN_COUNT + 1,
        ..Default::default()
    };
    assert!(matches!(
        train_through_the_file_error(too_many_tokens),
        Err(Error::InvalidOption(_))
    ));
    assert!(train_through_the_file_error(TrainTokenizerOptions::default()).is_ok());
}

#[test]
fn value_types_never_change() {
    let _: u64 = DEFAULT_BLOCK_SIZE_LIMIT;
    let _: u8 = DEFAULT_COMPRESSION_LEVEL;
    let _: usize = DEFAULT_CACHED_BLOCK_COUNT;
    let _: usize = DEFAULT_MEMORY_BUDGET;
    let _: usize = DEFAULT_TOKEN_COUNT;
    let _: usize = MAX_TOKEN_COUNT;

    let write_options = WriteToknOptions::default();
    let _: u64 = write_options.block_size_limit;
    let _: u8 = write_options.compression_level;
    let _: usize = ParseToknOptions::default().cached_block_count;
    let training_options = ReadTrainingOptions::default();
    let _: usize = training_options.memory_budget;
    let _: usize = training_options.thread_count;
    let _: Option<u64> = training_options.shuffle_seed;
    let _: usize = TrainTokenizerOptions::default().token_count;

    let row = Row::default();
    let _: Vec<u16> = row.input;
    let _: Vec<u16> = row.output;
}

#[test]
fn traits_never_go_away() {
    is_options::<WriteToknOptions>();
    is_options::<ParseToknOptions>();
    is_options::<AppendToknOptions>();
    is_options::<RepairToknOptions>();
    is_options::<ReadTrainingOptions>();
    is_options::<TrainTokenizerOptions>();
    is_options::<Tokenizer>();
    is_options::<Batch>();
    is_options::<Row>();

    is_data::<Row>();
    is_data::<Block>();
    is_data::<Batch>();
    is_data::<TrainingRow<'static>>();

    is_handle::<Writer>();
    is_handle::<Appender>();
    is_handle::<Reader>();
    is_handle::<TrainingReader>();
    is_handle::<Block>();
    is_handle::<TrainingRow<'static>>();
    is_send_and_sync::<Error>();
}

#[test]
fn handles_and_training_rows_can_be_printed_and_copied() {
    let file = TestFile::with_rows("print");
    {
        let reader = parse_tokn(file.path(), ParseToknOptions::default()).unwrap();
        assert!(format!("{reader:?}").starts_with("Reader"));
        let mut training_reader =
            read_training(file.path(), ReadTrainingOptions::default()).unwrap();
        assert!(format!("{training_reader:?}").starts_with("TrainingReader"));
        let training_row = training_reader.next_row().unwrap().unwrap();
        let copied_row = training_row;
        assert_eq!(copied_row, training_row);
        let input: &[u16] = training_row.input;
        let output: &[u16] = training_row.output;
        assert_eq!((input, output), (&[0, 1, 2][..], &[3, 4][..]));
    }

    let appender = append_tokn(file.path(), AppendToknOptions::default()).unwrap();
    assert!(format!("{appender:?}").starts_with("Appender"));
    appender.finish().unwrap();
    let tokenizer_bytes = Tokenizer::new().to_bytes();
    let writer = write_tokn(file.path(), &tokenizer_bytes, WriteToknOptions::default()).unwrap();
    assert!(format!("{writer:?}").starts_with("Writer"));
    let missing_file = parse_tokn("no such file.tokn", ParseToknOptions::default());
    assert!(matches!(missing_file.unwrap_err(), Error::Io(_)));
}

#[test]
fn a_huge_cached_block_count_is_accepted() {
    let file = TestFile::with_rows("cache");
    for cached_block_count in [1, 2, usize::MAX] {
        let options = ParseToknOptions {
            cached_block_count,
            ..Default::default()
        };
        let reader = parse_tokn(file.path(), options).unwrap();
        assert!(reader.block_count() > 2);
        for row_index in (0..ROW_COUNT).chain(0..ROW_COUNT).rev() {
            let row = reader.read_row(u64::from(row_index)).unwrap();
            assert_eq!(row.input, [row_index, 1, 2]);
            assert_eq!(row.output, [3, 4]);
        }
    }
}

#[test]
fn a_batch_of_zero_rows_is_refused() {
    let file = TestFile::with_rows("zero");
    let mut training_reader = read_training(file.path(), ReadTrainingOptions::default()).unwrap();
    assert!(matches!(
        training_reader.next_batch(0),
        Err(Error::InvalidOption(_))
    ));
    let mut batch = Batch::new();
    assert!(matches!(
        training_reader.fill_batch(&mut batch, 0),
        Err(Error::InvalidOption(_))
    ));
    let first_batch = training_reader.next_batch(1).unwrap().unwrap();
    assert_eq!(first_batch.get_input(0), [0, 1, 2]);
    let other_rows = training_reader.next_batch(usize::MAX).unwrap().unwrap();
    assert_eq!(other_rows.row_count(), usize::from(ROW_COUNT) - 1);
    assert!(training_reader.next_batch(1).unwrap().is_none());
}

#[test]
fn append_refuses_a_compression_level_it_cannot_write() {
    let file = TestFile::with_rows("level");
    let mut file_bytes = std::fs::read(file.path()).unwrap();
    file_bytes[COMPRESSION_LEVEL_OFFSET] = 5;
    let checksum = crc32fast::hash(&file_bytes[..HEADER_CHECKSUM_OFFSET]);
    file_bytes[HEADER_CHECKSUM_OFFSET..HEADER_CHECKSUM_OFFSET + 4]
        .copy_from_slice(&checksum.to_le_bytes());
    std::fs::write(file.path(), &file_bytes).unwrap();

    let appender = append_tokn(file.path(), AppendToknOptions::default());
    assert!(matches!(appender, Err(Error::InvalidOption(_))));
    assert_eq!(std::fs::read(file.path()).unwrap(), file_bytes);
    let reader = parse_tokn(file.path(), ParseToknOptions::default()).unwrap();
    assert_eq!(reader.row_count(), u64::from(ROW_COUNT));
    assert_eq!(reader.read_row(7).unwrap().input, [7, 1, 2]);
}
