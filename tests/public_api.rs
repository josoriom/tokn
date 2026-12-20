#![allow(clippy::needless_update)]

use std::path::{Path, PathBuf};

use tokn::{
    AppendToknOptions, Appender, Batch, Block, DEFAULT_BLOCK_SIZE_LIMIT,
    DEFAULT_CACHED_BLOCK_COUNT, DEFAULT_COMPRESSION_LEVEL, DEFAULT_MEMORY_BUDGET,
    DEFAULT_TOKEN_COUNT, Error, MAX_TOKEN_COUNT, ParseToknOptions, ReadTrainingOptions, Reader,
    RepairToknOptions, Result, Row, Tokenizer, TokenizerError, TrainTokenizerOptions,
    TrainingReader, TrainingRow, WriteToknOptions, Writer, append_tokn, parse_tokn, read_training,
    repair_tokn, write_tokn,
};

const END_TOKEN: &str = "<|end|>";
const TEXTS: [(&str, &str, &str); 4] = [
    (
        "add two numbers",
        "fn add(a: i32, b: i32) -> i32 { a + b }",
        "row 0",
    ),
    (
        "add three numbers",
        "fn add(a: i32, b: i32, c: i32) -> i32 { a + b + c }",
        "row 1",
    ),
    ("say hello ñ 日本", "println!(\"hello\");", "row 2"),
    ("", "", "row 3"),
];
const APPENDED_TEXT: (&str, &str, &str) = ("say bye", "println!(\"bye\");", "row 4");

struct TestFile {
    path: PathBuf,
}

impl TestFile {
    fn new(name: &str) -> Self {
        let file_name = format!("tokn_public_api_{}_{}.tokn", std::process::id(), name);
        Self {
            path: std::env::temp_dir().join(file_name),
        }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn text_path(&self) -> &str {
        self.path.to_str().unwrap()
    }
}

impl Drop for TestFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn train_tokenizer() -> Tokenizer {
    let texts: Vec<&str> = TEXTS
        .iter()
        .flat_map(|(input, output, _)| [*input, *output])
        .collect();
    let mut tokenizer = Tokenizer::new();
    let options = TrainTokenizerOptions {
        token_count: 300,
        ..Default::default()
    };
    tokenizer.train(&texts, options).unwrap();
    tokenizer.add_special_token(END_TOKEN).unwrap();
    tokenizer
}

fn encode_output(tokenizer: &Tokenizer, output: &str) -> Vec<u16> {
    let mut tokens = tokenizer.encode_plain(output);
    tokens.extend(tokenizer.encode(END_TOKEN));
    tokens
}

fn write_test_file(path: &Path, tokenizer: &Tokenizer, options: WriteToknOptions) {
    let mut writer: Writer = write_tokn(path, &tokenizer.to_bytes(), options).unwrap();
    for (input, output, metadata) in TEXTS {
        let input_tokens = tokenizer.encode_plain(input);
        let output_tokens = encode_output(tokenizer, output);
        writer
            .add_row(&input_tokens, &output_tokens, Some(metadata))
            .unwrap();
    }
    writer.finish().unwrap();
}

fn small_blocks() -> WriteToknOptions {
    WriteToknOptions {
        block_size_limit: 64,
        ..Default::default()
    }
}

#[test]
fn defaults_never_change() {
    assert_eq!(DEFAULT_BLOCK_SIZE_LIMIT, 1_048_576);
    assert_eq!(DEFAULT_COMPRESSION_LEVEL, 22);
    assert_eq!(DEFAULT_CACHED_BLOCK_COUNT, 8);
    assert_eq!(DEFAULT_MEMORY_BUDGET, 1_073_741_824);
    assert_eq!(DEFAULT_TOKEN_COUNT, 8192);
    assert_eq!(MAX_TOKEN_COUNT, 65_536);

    let write_options = WriteToknOptions::default();
    assert_eq!(write_options.block_size_limit, 1_048_576);
    assert_eq!(write_options.compression_level, 22);

    let parse_options = ParseToknOptions::default();
    assert_eq!(parse_options.cached_block_count, 8);

    let training_options = ReadTrainingOptions::default();
    let core_count = std::thread::available_parallelism().unwrap().get();
    assert_eq!(training_options.memory_budget, 1_073_741_824);
    assert_eq!(training_options.thread_count, core_count);
    assert_eq!(training_options.shuffle_seed, None);

    let train_options = TrainTokenizerOptions::default();
    assert_eq!(train_options.token_count, 8192);

    let append_options = AppendToknOptions {
        ..Default::default()
    };
    let repair_options = RepairToknOptions {
        ..Default::default()
    };
    assert_eq!(AppendToknOptions::default(), append_options);
    assert_eq!(RepairToknOptions::default(), repair_options);
}

#[test]
fn every_options_struct_takes_one_field_and_the_defaults() {
    let write_options = WriteToknOptions {
        compression_level: 12,
        ..Default::default()
    };
    assert_eq!(write_options.block_size_limit, DEFAULT_BLOCK_SIZE_LIMIT);
    assert_eq!(write_options.clone(), write_options);

    let parse_options = ParseToknOptions {
        cached_block_count: 2,
        ..Default::default()
    };
    assert_eq!(parse_options.clone().cached_block_count, 2);

    let training_options = ReadTrainingOptions {
        shuffle_seed: Some(7),
        ..Default::default()
    };
    assert_eq!(training_options.memory_budget, DEFAULT_MEMORY_BUDGET);
    assert_eq!(training_options.clone(), training_options);

    let train_options = TrainTokenizerOptions {
        token_count: 300,
        ..Default::default()
    };
    assert_eq!(train_options.clone().token_count, 300);

    let append_options = AppendToknOptions {
        ..Default::default()
    };
    let repair_options = RepairToknOptions {
        ..Default::default()
    };
    assert_eq!(append_options.clone(), AppendToknOptions::default());
    assert_eq!(repair_options.clone(), RepairToknOptions::default());
}

#[test]
fn tokenizer_methods_hold() {
    let mut tokenizer = train_tokenizer();
    let default_tokenizer = Tokenizer::default();
    assert_eq!(default_tokenizer, Tokenizer::new());
    assert_eq!(default_tokenizer.token_count(), 256);
    assert!(tokenizer.token_count() > 256);
    assert!(tokenizer.token_count() <= 301);
    assert!(tokenizer.extends(&default_tokenizer));
    assert!(!default_tokenizer.extends(&tokenizer));

    let end_id = tokenizer.find_token_id(END_TOKEN.as_bytes()).unwrap();
    assert!(tokenizer.is_special(end_id));
    assert!(!tokenizer.is_special(0));
    assert_eq!(tokenizer.get_token(end_id), Some(END_TOKEN.as_bytes()));
    assert_eq!(tokenizer.get_token(u16::MAX), None);
    assert_eq!(tokenizer.add_special_token(END_TOKEN), Ok(end_id));

    let new_id = tokenizer.add_token(b"a brand new token").unwrap();
    assert_eq!(tokenizer.add_token(b"a brand new token"), Ok(new_id));
    assert_eq!(tokenizer.find_token_id(b"a brand new token"), Some(new_id));

    let text = format!("fn add ñ 日本 {END_TOKEN}");
    let tokens = tokenizer.encode(&text);
    let plain_tokens = tokenizer.encode_plain(&text);
    assert!(tokens.contains(&end_id));
    assert!(!plain_tokens.contains(&end_id));
    assert_eq!(tokenizer.decode(&tokens).unwrap(), text);
    assert_eq!(tokenizer.decode(&plain_tokens).unwrap(), text);
    assert_eq!(tokenizer.decode_bytes(&tokens).unwrap(), text.as_bytes());

    let stored_tokenizer = Tokenizer::from_bytes(&tokenizer.to_bytes()).unwrap();
    assert_eq!(stored_tokenizer, tokenizer);
    assert_eq!(stored_tokenizer.clone().encode(&text), tokens);
}

#[test]
fn tokenizer_errors_hold() {
    let mut tokenizer = Tokenizer::new();
    let too_many_tokens = TrainTokenizerOptions {
        token_count: MAX_TOKEN_COUNT + 1,
        ..Default::default()
    };
    assert!(matches!(
        tokenizer.train(&["text"], too_many_tokens),
        Err(TokenizerError::InvalidOption(_))
    ));
    assert_eq!(tokenizer.add_token(b""), Err(TokenizerError::EmptyToken));
    assert_eq!(
        tokenizer.add_token(&vec![b'a'; 65_536]),
        Err(TokenizerError::TokenTooLong)
    );
    assert_eq!(
        tokenizer.add_special_token("a"),
        Err(TokenizerError::TokenIsNotSpecial)
    );
    assert_eq!(
        tokenizer.decode(&[9_999]),
        Err(TokenizerError::UnknownTokenId(9_999))
    );
    assert_eq!(tokenizer.decode(&[0xff]), Err(TokenizerError::InvalidText));
    assert!(matches!(
        Tokenizer::from_bytes(b"not a tokenizer"),
        Err(TokenizerError::InvalidBytes(_))
    ));
    assert!(!TokenizerError::EmptyToken.to_string().is_empty());
}

#[test]
fn write_then_parse_gives_every_row_back() {
    let file = TestFile::new("parse");
    let tokenizer = train_tokenizer();
    write_test_file(file.path(), &tokenizer, small_blocks());

    let reader: Reader = parse_tokn(file.text_path(), ParseToknOptions::default()).unwrap();
    assert_eq!(reader.row_count(), 4);
    assert!(reader.block_count() > 1);
    assert_eq!(reader.block_size_limit(), 64);
    assert_eq!(reader.get_tokenizer(), tokenizer.to_bytes());

    for (row_index, (input, output, metadata)) in TEXTS.iter().enumerate() {
        let row_index = row_index as u64;
        let row: Row = reader.read_row(row_index).unwrap();
        assert_eq!(row.input, tokenizer.encode_plain(input));
        assert_eq!(row.output, encode_output(&tokenizer, output));
        assert_eq!(reader.get_input_length(row_index).unwrap(), row.input.len());
        assert_eq!(
            reader.get_output_length(row_index).unwrap(),
            row.output.len()
        );
        assert_eq!(
            reader.read_metadata(row_index).unwrap().as_deref(),
            Some(*metadata)
        );

        let block_index = reader.find_block(row_index).unwrap();
        let block: Block = reader.read_block(block_index).unwrap();
        let row_in_block = (row_index - block.first_row()) as usize;
        assert!(row_in_block < block.row_count());
        assert_eq!(block.get_input(row_in_block), row.input);
        assert_eq!(block.get_output(row_in_block), row.output);
        assert_eq!(block.get_row(row_in_block), row);
        let token_count = block.token_count();
        let (tokens, bounds) = block.clone().into_tokens_and_bounds();
        assert_eq!(tokens.len(), token_count);
        assert_eq!(bounds.len(), block.row_count() * 2 + 1);
    }
}

#[test]
fn append_adds_rows_and_a_bigger_tokenizer() {
    let file = TestFile::new("append");
    let tokenizer = train_tokenizer();
    write_test_file(file.path(), &tokenizer, WriteToknOptions::default());

    let mut bigger_tokenizer = tokenizer.clone();
    let new_id = bigger_tokenizer.add_token(b"bye").unwrap();
    let (input, output, metadata) = APPENDED_TEXT;
    let input_tokens = bigger_tokenizer.encode_plain(input);
    let mut output_tokens = encode_output(&bigger_tokenizer, output);
    output_tokens.push(new_id);

    let mut appender: Appender = append_tokn(file.path(), AppendToknOptions::default()).unwrap();
    assert!(matches!(
        appender.add_row(&input_tokens, &output_tokens, None),
        Err(Error::UnknownTokenId(_))
    ));
    assert!(matches!(
        appender.set_tokenizer(&Tokenizer::new().to_bytes()),
        Err(Error::TokenizerChangesOldTokens)
    ));
    appender
        .set_tokenizer(&bigger_tokenizer.to_bytes())
        .unwrap();
    appender
        .add_row(&input_tokens, &output_tokens, Some(metadata))
        .unwrap();
    appender.finish().unwrap();

    let cached_one_block = ParseToknOptions {
        cached_block_count: 1,
        ..Default::default()
    };
    let reader = parse_tokn(file.path(), cached_one_block).unwrap();
    assert_eq!(reader.row_count(), 5);
    assert_eq!(reader.get_tokenizer(), bigger_tokenizer.to_bytes());
    let row = reader.read_row(4).unwrap();
    assert_eq!(bigger_tokenizer.decode(&row.input).unwrap(), input);
    assert_eq!(row.output, output_tokens);
    assert_eq!(reader.read_metadata(4).unwrap().as_deref(), Some(metadata));
    assert_eq!(reader.read_row(0).unwrap(), reader.read_row(0).unwrap());
}

#[test]
fn read_training_gives_rows_and_batches() {
    let file = TestFile::new("training");
    let tokenizer = train_tokenizer();
    write_test_file(file.path(), &tokenizer, small_blocks());

    let plain_options = ReadTrainingOptions {
        thread_count: 2,
        ..Default::default()
    };
    let mut training_reader: TrainingReader =
        read_training(file.text_path(), plain_options).unwrap();
    assert_eq!(training_reader.row_count(), 4);
    assert!(training_reader.block_count() > 1);
    assert_eq!(training_reader.get_tokenizer(), tokenizer.to_bytes());
    assert_eq!(training_reader.memory_budget(), DEFAULT_MEMORY_BUDGET);
    assert_eq!(training_reader.memory_in_use(), 0);
    assert_eq!(training_reader.epoch(), 0);

    let first_row: TrainingRow = training_reader.next_row().unwrap().unwrap();
    assert_eq!(first_row.input, tokenizer.encode_plain(TEXTS[0].0));
    assert_eq!(first_row.output, encode_output(&tokenizer, TEXTS[0].1));
    assert!(training_reader.memory_in_use() > 0);
    assert!(training_reader.peak_memory_in_use() > 0);

    let mut batch = Batch::new();
    assert_eq!(batch, Batch::default());
    assert!(batch.is_empty());
    training_reader.fill_batch(&mut batch, 2).unwrap();
    assert_eq!(batch.row_count(), 2);
    assert_eq!(batch.bounds().len(), 5);
    assert_eq!(batch.tokens().len(), batch.token_count());
    assert_eq!(batch.get_input(0), tokenizer.encode_plain(TEXTS[1].0));
    assert_eq!(batch.get_output(1), encode_output(&tokenizer, TEXTS[2].1));
    let token_count = batch.token_count();
    let (tokens, bounds) = batch.clone().into_tokens_and_bounds();
    assert_eq!(tokens.len(), token_count);
    assert_eq!(bounds[4], token_count);

    let last_batch = training_reader.next_batch(2).unwrap().unwrap();
    assert_eq!(last_batch.row_count(), 1);
    assert!(training_reader.next_batch(2).unwrap().is_none());
    training_reader.start_next_epoch().unwrap();
    assert_eq!(training_reader.epoch(), 1);
    assert_eq!(
        training_reader.next_batch(8).unwrap().unwrap().row_count(),
        4
    );

    let shuffle_options = ReadTrainingOptions {
        memory_budget: 1024 * 1024,
        thread_count: 1,
        shuffle_seed: Some(7),
        ..Default::default()
    };
    let mut shuffle_reader = read_training(file.path(), shuffle_options).unwrap();
    assert_eq!(shuffle_reader.memory_budget(), 1024 * 1024);
    assert_eq!(
        shuffle_reader.next_batch(8).unwrap().unwrap().row_count(),
        4
    );
}

#[test]
fn repair_brings_a_cut_file_back() {
    let file = TestFile::new("repair");
    let tokenizer = train_tokenizer();
    write_test_file(file.path(), &tokenizer, small_blocks());
    let good_bytes = std::fs::read(file.path()).unwrap();
    std::fs::write(file.path(), &good_bytes[..good_bytes.len() - 10]).unwrap();

    assert!(matches!(
        parse_tokn(file.path(), ParseToknOptions::default()),
        Err(Error::Incomplete)
    ));
    assert!(matches!(
        append_tokn(file.path(), AppendToknOptions::default()),
        Err(Error::Incomplete)
    ));
    assert!(matches!(
        read_training(file.path(), ReadTrainingOptions::default()),
        Err(Error::Incomplete)
    ));
    repair_tokn(file.path(), RepairToknOptions::default()).unwrap();
    assert_eq!(std::fs::read(file.path()).unwrap(), good_bytes);
    repair_tokn(file.text_path(), RepairToknOptions::default()).unwrap();
    assert_eq!(std::fs::read(file.path()).unwrap(), good_bytes);
}

#[test]
fn wrong_options_are_refused_with_a_clear_error() {
    let file = TestFile::new("options");
    let tokenizer = train_tokenizer();
    let no_block_size = WriteToknOptions {
        block_size_limit: 0,
        ..Default::default()
    };
    let unknown_level = WriteToknOptions {
        compression_level: 5,
        ..Default::default()
    };
    for options in [no_block_size, unknown_level] {
        assert!(matches!(
            write_tokn(file.path(), &tokenizer.to_bytes(), options),
            Err(Error::InvalidOption(_))
        ));
    }
    assert!(!file.path().exists());

    for compression_level in [1, 9, 12, 22] {
        let options = WriteToknOptions {
            compression_level,
            ..Default::default()
        };
        write_test_file(file.path(), &tokenizer, options);
    }

    let no_cached_blocks = ParseToknOptions {
        cached_block_count: 0,
        ..Default::default()
    };
    assert!(matches!(
        parse_tokn(file.path(), no_cached_blocks),
        Err(Error::InvalidOption(_))
    ));
    let no_memory = ReadTrainingOptions {
        memory_budget: 0,
        ..Default::default()
    };
    let no_threads = ReadTrainingOptions {
        thread_count: 0,
        ..Default::default()
    };
    for options in [no_memory, no_threads] {
        assert!(matches!(
            read_training(file.path(), options),
            Err(Error::InvalidOption(_))
        ));
    }
}

#[test]
fn file_errors_hold() {
    let file = TestFile::new("errors");
    let missing_file = TestFile::new("missing");
    let tokenizer = train_tokenizer();
    write_test_file(file.path(), &tokenizer, WriteToknOptions::default());
    let reader = parse_tokn(file.path(), ParseToknOptions::default()).unwrap();

    let missing: Result<Reader> = parse_tokn(missing_file.path(), ParseToknOptions::default());
    assert!(matches!(missing, Err(Error::Io(_))));
    assert!(matches!(
        write_tokn(
            missing_file.path(),
            b"not a tokenizer",
            WriteToknOptions::default()
        ),
        Err(Error::InvalidTokenizer(TokenizerError::InvalidBytes(_)))
    ));
    assert!(matches!(reader.read_row(4), Err(Error::RowOutOfRange(4))));
    assert!(matches!(reader.find_block(4), Err(Error::RowOutOfRange(4))));
    assert!(matches!(
        reader.read_block(1),
        Err(Error::BlockOutOfRange(1))
    ));

    std::fs::write(missing_file.path(), b"this is not a tokn file").unwrap();
    assert!(matches!(
        parse_tokn(missing_file.path(), ParseToknOptions::default()),
        Err(Error::NotATokenFile)
    ));
    assert!(matches!(
        repair_tokn(missing_file.path(), RepairToknOptions::default()),
        Err(Error::NotATokenFile)
    ));
    assert!(!Error::Incomplete.to_string().is_empty());
}

#[test]
fn every_error_name_holds() {
    let names = [
        get_error_name(&Error::NotATokenFile),
        get_error_name(&Error::Incomplete),
        get_error_name(&Error::ChecksumMismatch),
        get_error_name(&Error::RowTooLong),
        get_error_name(&Error::TokenizerChangesOldTokens),
    ];
    assert!(names.iter().all(|name| *name != "other"));
}

fn get_error_name(error: &Error) -> &'static str {
    match error {
        Error::Io(_) => "Io",
        Error::NotATokenFile => "NotATokenFile",
        Error::UnsupportedVersion(_) => "UnsupportedVersion",
        Error::UnsupportedElementWidth(_) => "UnsupportedElementWidth",
        Error::UnsupportedCodec(_) => "UnsupportedCodec",
        Error::Incomplete => "Incomplete",
        Error::ChecksumMismatch => "ChecksumMismatch",
        Error::Damaged(_) => "Damaged",
        Error::RowOutOfRange(_) => "RowOutOfRange",
        Error::BlockOutOfRange(_) => "BlockOutOfRange",
        Error::RowTooLong => "RowTooLong",
        Error::InvalidTokenizer(_) => "InvalidTokenizer",
        Error::TokenizerChangesOldTokens => "TokenizerChangesOldTokens",
        Error::UnknownTokenId(_) => "UnknownTokenId",
        Error::InvalidOption(_) => "InvalidOption",
        Error::Compress(_) => "Compress",
        Error::Decompress(_) => "Decompress",
        _ => "other",
    }
}
