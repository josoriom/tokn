use std::path::{Path, PathBuf};

use tokn::{
    AppendToknOptions, Error, ParseToknOptions, ReadTrainingOptions, RepairToknOptions, Tokenizer,
    WriteToknOptions, append_tokn, parse_tokn, read_training, repair_tokn, write_tokn,
};

struct TestFile {
    path: PathBuf,
}

impl TestFile {
    fn new(name: &str) -> Self {
        let file_name = format!("tokn_lock_{}_{}.tokn", std::process::id(), name);
        let test_file = Self {
            path: std::env::temp_dir().join(file_name),
        };
        write_rows(test_file.path(), 3);
        test_file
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

fn write_rows(path: &Path, row_count: u16) {
    let tokenizer = Tokenizer::new().to_bytes();
    let mut writer = write_tokn(path, &tokenizer, WriteToknOptions::default()).unwrap();
    for row in 0..row_count {
        writer.add_row(&[row], &[row, row], None).unwrap();
    }
    writer.finish().unwrap();
}

fn is_file_in_use<T>(result: tokn::Result<T>) -> bool {
    matches!(result, Err(Error::FileInUse))
}

#[test]
fn second_appender_is_refused_while_first_is_open() {
    let file = TestFile::new("two_appenders");
    let mut first = append_tokn(file.path(), AppendToknOptions::default()).unwrap();
    assert!(is_file_in_use(append_tokn(
        file.path(),
        AppendToknOptions::default()
    )));
    first.add_row(&[7], &[7], None).unwrap();
    first.finish().unwrap();
    let mut second = append_tokn(file.path(), AppendToknOptions::default()).unwrap();
    second.add_row(&[8], &[8], None).unwrap();
    second.finish().unwrap();
    let reader = parse_tokn(file.path(), ParseToknOptions::default()).unwrap();
    assert_eq!(reader.row_count(), 5);
}

#[test]
fn appender_is_unlocked_when_dropped() {
    let file = TestFile::new("dropped_appender");
    drop(append_tokn(file.path(), AppendToknOptions::default()).unwrap());
    append_tokn(file.path(), AppendToknOptions::default())
        .unwrap()
        .finish()
        .unwrap();
}

#[test]
fn writer_is_refused_and_does_not_truncate_while_reader_is_open() {
    let file = TestFile::new("writer_and_reader");
    let reader = parse_tokn(file.path(), ParseToknOptions::default()).unwrap();
    let tokenizer = Tokenizer::new().to_bytes();
    assert!(is_file_in_use(write_tokn(
        file.path(),
        &tokenizer,
        WriteToknOptions::default()
    )));
    assert_eq!(reader.get_output_length(2).unwrap(), 2);
    assert_eq!(reader.read_row(2).unwrap().output, vec![2, 2]);
}

#[test]
fn appender_is_refused_while_reader_is_open() {
    let file = TestFile::new("appender_and_reader");
    let reader = parse_tokn(file.path(), ParseToknOptions::default()).unwrap();
    assert!(is_file_in_use(append_tokn(
        file.path(),
        AppendToknOptions::default()
    )));
    drop(reader);
    append_tokn(file.path(), AppendToknOptions::default())
        .unwrap()
        .finish()
        .unwrap();
}

#[test]
fn repair_is_refused_while_reader_is_open() {
    let file = TestFile::new("repair_and_reader");
    let _reader = parse_tokn(file.path(), ParseToknOptions::default()).unwrap();
    assert!(is_file_in_use(repair_tokn(
        file.path(),
        RepairToknOptions::default()
    )));
}

#[test]
fn appender_is_refused_while_training_reader_is_open() {
    let file = TestFile::new("appender_and_training_reader");
    let _training_reader = read_training(file.path(), ReadTrainingOptions::default()).unwrap();
    assert!(is_file_in_use(append_tokn(
        file.path(),
        AppendToknOptions::default()
    )));
}

#[test]
fn reader_is_refused_while_writer_is_open() {
    let file = TestFile::new("reader_and_writer");
    let tokenizer = Tokenizer::new().to_bytes();
    std::fs::remove_file(file.path()).unwrap();
    let writer = write_tokn(file.path(), &tokenizer, WriteToknOptions::default()).unwrap();
    assert!(is_file_in_use(parse_tokn(
        file.path(),
        ParseToknOptions::default()
    )));
    writer.finish().unwrap();
    parse_tokn(file.path(), ParseToknOptions::default()).unwrap();
}

#[test]
fn many_readers_can_share_a_file() {
    let file = TestFile::new("many_readers");
    let first = parse_tokn(file.path(), ParseToknOptions::default()).unwrap();
    let second = parse_tokn(file.path(), ParseToknOptions::default()).unwrap();
    assert_eq!(first.row_count(), second.row_count());
}
