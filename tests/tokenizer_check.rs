#![allow(clippy::needless_update)]

use std::path::{Path, PathBuf};

use tokn::{
    AppendToknOptions, Error, ParseToknOptions, RepairToknOptions, Tokenizer,
    TrainTokenizerOptions, WriteToknOptions, append_tokn, parse_tokn, repair_tokn, write_tokn,
};

const END_TOKEN: &str = "<|end|>";
const MERGE_RULE_SIZE: usize = 6;

struct TestFile {
    path: PathBuf,
}

impl TestFile {
    fn new(name: &str) -> Self {
        let file_name = format!("tokn_check_{}_{}.tokn", std::process::id(), name);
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
}

impl Drop for TestFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn make_old_tokenizer() -> Tokenizer {
    let mut tokenizer = Tokenizer::new();
    tokenizer
        .train(
            &["aaa", "aaa", "aaa"],
            TrainTokenizerOptions {
                token_count: 258,
                ..Default::default()
            },
        )
        .unwrap();
    tokenizer.add_special_token(END_TOKEN).unwrap();
    tokenizer.add_token(b"last old token").unwrap();
    tokenizer
}

fn make_tokenizer_with_last_tokens(last_tokens: &[&[u8]]) -> Tokenizer {
    let mut tokenizer = Tokenizer::new();
    tokenizer
        .train(
            &["aaa", "aaa", "aaa"],
            TrainTokenizerOptions {
                token_count: 258,
                ..Default::default()
            },
        )
        .unwrap();
    for token in last_tokens {
        tokenizer.add_token(token).unwrap();
    }
    tokenizer
}

fn swap_sides_of_last_merge_rule(tokenizer: &Tokenizer) -> Vec<u8> {
    let mut bytes = tokenizer.to_bytes();
    let rule_start = bytes.len() - MERGE_RULE_SIZE;
    bytes.swap(rule_start, rule_start + 2);
    bytes.swap(rule_start + 1, rule_start + 3);
    bytes
}

fn write_old_file(path: &Path, tokenizer: &Tokenizer) {
    let mut writer = write_tokn(path, &tokenizer.to_bytes(), WriteToknOptions::default()).unwrap();
    writer
        .add_row(&tokenizer.encode("aaa"), &tokenizer.encode(END_TOKEN), None)
        .unwrap();
    writer.finish().unwrap();
}

fn check_tokenizer_is_refused(name: &str, new_tokenizer: &[u8]) {
    let file = TestFile::new(name);
    write_old_file(file.path(), &make_old_tokenizer());
    let bytes_before = file.read_bytes();
    let mut appender = append_tokn(file.path(), AppendToknOptions::default()).unwrap();
    assert!(matches!(
        appender.set_tokenizer(new_tokenizer),
        Err(Error::TokenizerChangesOldTokens)
    ));
    assert_eq!(file.read_bytes(), bytes_before);
    appender.finish().unwrap();
    assert_eq!(file.read_bytes(), bytes_before);
}

#[test]
fn append_with_an_extended_tokenizer_keeps_the_old_text() {
    let old_texts = ["fn mean(values: &[f64]) -> f64 ñ 日本", "aaa aaa 🙂"];
    let new_text = "def mean(values):\n    return sum(values) / len(values)\n";
    let mut old_tokenizer = Tokenizer::new();
    old_tokenizer
        .train(
            &old_texts,
            TrainTokenizerOptions {
                token_count: 280,
                ..Default::default()
            },
        )
        .unwrap();
    let file = TestFile::new("extended");
    let mut writer = write_tokn(
        file.path(),
        &old_tokenizer.to_bytes(),
        WriteToknOptions::default(),
    )
    .unwrap();
    for text in old_texts {
        let ids = old_tokenizer.encode_plain(text);
        writer.add_row(&ids, &ids, None).unwrap();
    }
    writer.finish().unwrap();

    let mut new_tokenizer = old_tokenizer.clone();
    new_tokenizer
        .train(
            &[new_text],
            TrainTokenizerOptions {
                token_count: 320,
                ..Default::default()
            },
        )
        .unwrap();
    new_tokenizer.add_special_token(END_TOKEN).unwrap();
    assert!(new_tokenizer.token_count() > old_tokenizer.token_count());
    assert!(new_tokenizer.extends(&old_tokenizer));
    assert!(!old_tokenizer.extends(&new_tokenizer));
    let mut appender = append_tokn(file.path(), AppendToknOptions::default()).unwrap();
    appender.set_tokenizer(&new_tokenizer.to_bytes()).unwrap();
    let new_ids = new_tokenizer.encode(&format!("{new_text}{END_TOKEN}"));
    appender.add_row(&new_ids, &[], None).unwrap();
    appender.finish().unwrap();

    let reader = parse_tokn(file.path(), ParseToknOptions::default()).unwrap();
    let stored_tokenizer = Tokenizer::from_bytes(reader.get_tokenizer()).unwrap();
    assert_eq!(stored_tokenizer, new_tokenizer);
    for (row_index, text) in old_texts.iter().enumerate() {
        let row = reader.read_row(row_index as u64).unwrap();
        assert_eq!(row.input, old_tokenizer.encode_plain(text));
        assert_eq!(stored_tokenizer.decode(&row.input).unwrap(), *text);
        assert_eq!(stored_tokenizer.decode(&row.output).unwrap(), *text);
    }
    let new_row = reader.read_row(old_texts.len() as u64).unwrap();
    assert_eq!(
        stored_tokenizer.decode(&new_row.input).unwrap(),
        format!("{new_text}{END_TOKEN}")
    );
}

#[test]
fn the_same_tokenizer_is_accepted_and_writes_nothing() {
    let file = TestFile::new("same");
    let tokenizer = make_old_tokenizer();
    write_old_file(file.path(), &tokenizer);
    let bytes_before = file.read_bytes();
    let mut appender = append_tokn(file.path(), AppendToknOptions::default()).unwrap();
    appender.set_tokenizer(&tokenizer.to_bytes()).unwrap();
    appender.finish().unwrap();
    assert_eq!(file.read_bytes(), bytes_before);
}

#[test]
fn a_tokenizer_with_a_changed_old_token_is_refused() {
    let changed = make_tokenizer_with_last_tokens(&[b"another token", b"last old token"]);
    check_tokenizer_is_refused("changed_token", &changed.to_bytes());
}

#[test]
fn a_tokenizer_with_a_dropped_token_is_refused() {
    let mut shorter = make_tokenizer_with_last_tokens(&[]);
    shorter.add_special_token(END_TOKEN).unwrap();
    check_tokenizer_is_refused("dropped_token", &shorter.to_bytes());
    let moved = make_tokenizer_with_last_tokens(&[b"last old token"]);
    check_tokenizer_is_refused("moved_token", &moved.to_bytes());
}

#[test]
fn a_tokenizer_with_a_special_token_turned_plain_is_refused() {
    let plain = make_tokenizer_with_last_tokens(&[END_TOKEN.as_bytes(), b"last old token"]);
    assert_eq!(plain.token_count(), make_old_tokenizer().token_count());
    check_tokenizer_is_refused("special_turned_plain", &plain.to_bytes());
}

#[test]
fn a_tokenizer_with_a_changed_merge_rule_is_refused() {
    let old_tokenizer = make_old_tokenizer();
    let changed_bytes = swap_sides_of_last_merge_rule(&old_tokenizer);
    let changed = Tokenizer::from_bytes(&changed_bytes).unwrap();
    assert_ne!(changed, old_tokenizer);
    for id in 0..old_tokenizer.token_count() as u16 {
        assert_eq!(changed.get_token(id), old_tokenizer.get_token(id));
        assert_eq!(changed.is_special(id), old_tokenizer.is_special(id));
    }
    check_tokenizer_is_refused("changed_merge_rule", &changed_bytes);
}

#[test]
fn bytes_that_are_not_a_tokenizer_are_refused() {
    let file = TestFile::new("not_a_tokenizer");
    assert!(matches!(
        write_tokn(file.path(), b"not a tokenizer", WriteToknOptions::default()),
        Err(Error::InvalidTokenizer(_))
    ));
    assert!(matches!(
        write_tokn(file.path(), b"", WriteToknOptions::default()),
        Err(Error::InvalidTokenizer(_))
    ));
    assert!(!file.path().exists());

    write_old_file(file.path(), &make_old_tokenizer());
    let bytes_before = file.read_bytes();
    let mut appender = append_tokn(file.path(), AppendToknOptions::default()).unwrap();
    assert!(matches!(
        appender.set_tokenizer(b"not a tokenizer"),
        Err(Error::InvalidTokenizer(_))
    ));
    drop(appender);
    assert_eq!(file.read_bytes(), bytes_before);
}

#[test]
fn a_row_with_an_unknown_token_id_is_refused() {
    let file = TestFile::new("unknown_id");
    let tokenizer = Tokenizer::new();
    let mut writer = write_tokn(
        file.path(),
        &tokenizer.to_bytes(),
        WriteToknOptions::default(),
    )
    .unwrap();
    writer.add_row(&[0, 255], &[255], None).unwrap();
    assert!(matches!(
        writer.add_row(&[1, 256, 2], &[], None),
        Err(Error::UnknownTokenId(256))
    ));
    assert!(matches!(
        writer.add_row(&[], &[3, 9000], Some("metadata")),
        Err(Error::UnknownTokenId(9000))
    ));
    writer.finish().unwrap();

    let mut appender = append_tokn(file.path(), AppendToknOptions::default()).unwrap();
    assert!(matches!(
        appender.add_row(&[256], &[], None),
        Err(Error::UnknownTokenId(256))
    ));
    appender.add_row(&[7], &[8], None).unwrap();
    appender.finish().unwrap();

    let reader = parse_tokn(file.path(), ParseToknOptions::default()).unwrap();
    assert_eq!(reader.row_count(), 2);
    assert_eq!(reader.read_row(0).unwrap().input, [0, 255]);
    assert_eq!(reader.read_row(1).unwrap().output, [8]);
    assert_eq!(reader.read_metadata(1).unwrap(), None);
}

#[test]
fn repair_keeps_the_last_tokenizer() {
    let file = TestFile::new("repair");
    let old_tokenizer = make_old_tokenizer();
    write_old_file(file.path(), &old_tokenizer);
    let mut new_tokenizer = old_tokenizer.clone();
    let new_id = new_tokenizer.add_token(b"a new token").unwrap();
    let mut appender = append_tokn(file.path(), AppendToknOptions::default()).unwrap();
    appender.set_tokenizer(&new_tokenizer.to_bytes()).unwrap();
    appender.add_row(&[new_id], &[], None).unwrap();
    appender.finish().unwrap();
    let good_bytes = file.read_bytes();

    let mut cut_bytes = good_bytes.clone();
    cut_bytes.truncate(good_bytes.len() - 10);
    std::fs::write(file.path(), &cut_bytes).unwrap();
    assert!(matches!(
        parse_tokn(file.path(), ParseToknOptions::default()),
        Err(Error::Incomplete)
    ));
    repair_tokn(file.path(), RepairToknOptions::default()).unwrap();
    assert_eq!(file.read_bytes(), good_bytes);
}
