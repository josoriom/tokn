#![allow(clippy::needless_update)]

use std::path::{Path, PathBuf};
use std::sync::LazyLock;
use std::sync::mpsc::channel;
use std::time::Duration;

use tokn::{
    Batch, MAX_TOKEN_COUNT, ParseToknOptions, ReadTrainingOptions, Tokenizer, TrainingReader,
    WriteToknOptions, parse_tokn, read_training, write_tokn,
};

static FULL_TOKENIZER_BYTES: LazyLock<Vec<u8>> = LazyLock::new(make_full_tokenizer_bytes);

fn make_full_tokenizer_bytes() -> Vec<u8> {
    let mut tokenizer = Tokenizer::new();
    for id in tokenizer.token_count()..MAX_TOKEN_COUNT {
        tokenizer.add_token(&(id as u16).to_le_bytes()).unwrap();
    }
    tokenizer.to_bytes()
}

const SMALL_BLOCK_SIZE: u64 = 4096;
const SMALL_BUDGET: usize = 96 * 1024;
const TIME_LIMIT: Duration = Duration::from_secs(60);

#[derive(Clone, Debug, PartialEq, Eq)]
struct TestRow {
    input: Vec<u16>,
    output: Vec<u16>,
}

struct TestFile {
    path: PathBuf,
}

impl TestFile {
    fn new(name: &str) -> Self {
        let file_name = format!("tokn_training_{}_{}.tokn", std::process::id(), name);
        Self {
            path: std::env::temp_dir().join(file_name),
        }
    }

    fn with_rows(name: &str, rows: &[TestRow], block_size_limit: u64) -> Self {
        let test_file = Self::new(name);
        let options = WriteToknOptions {
            block_size_limit,
            ..WriteToknOptions::default()
        };
        let mut writer = write_tokn(test_file.path(), &FULL_TOKENIZER_BYTES, options).unwrap();
        for row in rows {
            writer.add_row(&row.input, &row.output, None).unwrap();
        }
        writer.finish().unwrap();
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

fn make_rows(row_count: usize, longest_part: usize) -> Vec<TestRow> {
    (0..row_count)
        .map(|row_index| {
            let input_length = 2 + (row_index * 7) % longest_part;
            let output_length = (row_index * 13) % longest_part;
            let mut input = vec![(row_index % 65536) as u16, (row_index / 65536) as u16];
            input.extend((2..input_length).map(|position| (row_index + position * 31) as u16));
            let output = (0..output_length)
                .map(|position| (row_index * 3 + position) as u16)
                .collect();
            TestRow { input, output }
        })
        .collect()
}

fn get_options(memory_budget: usize, shuffle_seed: Option<u64>) -> ReadTrainingOptions {
    ReadTrainingOptions {
        memory_budget,
        thread_count: 4,
        shuffle_seed,
        ..Default::default()
    }
}

fn read_epoch(training_reader: &mut TrainingReader) -> Vec<TestRow> {
    let mut rows = Vec::new();
    while let Some(row) = training_reader.next_row().unwrap() {
        rows.push(TestRow {
            input: row.input.to_vec(),
            output: row.output.to_vec(),
        });
    }
    rows
}

fn read_epoch_in_batches(training_reader: &mut TrainingReader, batch_size: usize) -> Vec<Batch> {
    let mut batches = Vec::new();
    while let Some(batch) = training_reader.next_batch(batch_size).unwrap() {
        batches.push(batch);
    }
    batches
}

fn get_rows_of_batches(batches: &[Batch]) -> Vec<TestRow> {
    batches
        .iter()
        .flat_map(|batch| {
            (0..batch.row_count()).map(|row_in_batch| TestRow {
                input: batch.get_input(row_in_batch).to_vec(),
                output: batch.get_output(row_in_batch).to_vec(),
            })
        })
        .collect()
}

fn sort_rows_by_file_order(mut rows: Vec<TestRow>) -> Vec<TestRow> {
    rows.sort_by_key(|row| usize::from(row.input[0]) + usize::from(row.input[1]) * 65536);
    rows
}

fn run_with_time_limit(work: impl FnOnce() + Send + 'static) {
    let (sender, receiver) = channel();
    std::thread::spawn(move || {
        work();
        let _ = sender.send(());
    });
    receiver
        .recv_timeout(TIME_LIMIT)
        .expect("the work did not end in time");
}

#[test]
fn plain_order_gives_every_row_in_file_order() {
    let rows = make_rows(3000, 60);
    let test_file = TestFile::with_rows("plain", &rows, SMALL_BLOCK_SIZE);
    let mut training_reader =
        read_training(test_file.path(), get_options(SMALL_BUDGET, None)).unwrap();
    assert!(training_reader.block_count() > 20);
    assert_eq!(training_reader.row_count(), 3000);
    assert_eq!(read_epoch(&mut training_reader), rows);
    assert!(training_reader.next_row().unwrap().is_none());
}

#[test]
fn shuffle_gives_every_row_exactly_once() {
    let rows = make_rows(3000, 60);
    let test_file = TestFile::with_rows("shuffle", &rows, SMALL_BLOCK_SIZE);
    let mut training_reader =
        read_training(test_file.path(), get_options(SMALL_BUDGET, Some(7))).unwrap();
    let shuffled_rows = read_epoch(&mut training_reader);
    assert_eq!(shuffled_rows.len(), rows.len());
    assert_ne!(shuffled_rows, rows);
    assert_eq!(sort_rows_by_file_order(shuffled_rows), rows);
}

#[test]
fn shuffle_mixes_rows_of_different_blocks() {
    let rows = make_rows(3000, 60);
    let test_file = TestFile::with_rows("mix", &rows, SMALL_BLOCK_SIZE);
    let reader = parse_tokn(test_file.path(), ParseToknOptions::default()).unwrap();
    let mut training_reader =
        read_training(test_file.path(), get_options(SMALL_BUDGET, Some(7))).unwrap();
    let shuffled_rows = read_epoch(&mut training_reader);
    let blocks: Vec<usize> = shuffled_rows
        .iter()
        .map(|row| u64::from(row.input[0]) + u64::from(row.input[1]) * 65536)
        .map(|row_index| reader.find_block(row_index).unwrap())
        .collect();
    let block_changes = blocks.windows(2).filter(|pair| pair[0] != pair[1]).count();
    assert!(block_changes > rows.len() / 2);
}

#[test]
fn the_same_seed_gives_the_same_order_and_another_seed_another_order() {
    let rows = make_rows(2000, 60);
    let test_file = TestFile::with_rows("seed", &rows, SMALL_BLOCK_SIZE);
    let read_with = |seed: u64, thread_count: usize| {
        let options = ReadTrainingOptions {
            memory_budget: SMALL_BUDGET,
            thread_count,
            shuffle_seed: Some(seed),
            ..Default::default()
        };
        let mut training_reader = read_training(test_file.path(), options).unwrap();
        read_epoch(&mut training_reader)
    };
    let first = read_with(11, 4);
    assert_eq!(first, read_with(11, 4));
    assert_eq!(first, read_with(11, 1));
    assert_ne!(first, read_with(12, 4));
}

#[test]
fn several_epochs_give_every_row_each_time() {
    let rows = make_rows(2000, 60);
    let test_file = TestFile::with_rows("epochs", &rows, SMALL_BLOCK_SIZE);
    let mut training_reader =
        read_training(test_file.path(), get_options(SMALL_BUDGET, Some(3))).unwrap();
    let mut epochs = Vec::new();
    for epoch in 0..4 {
        assert_eq!(training_reader.epoch(), epoch);
        let epoch_rows = read_epoch(&mut training_reader);
        assert_eq!(sort_rows_by_file_order(epoch_rows.clone()), rows);
        epochs.push(epoch_rows);
        training_reader.start_next_epoch().unwrap();
    }
    assert_ne!(epochs[0], epochs[1]);
    assert_ne!(epochs[1], epochs[2]);
    let mut second_reader =
        read_training(test_file.path(), get_options(SMALL_BUDGET, Some(3))).unwrap();
    assert_eq!(read_epoch(&mut second_reader), epochs[0]);
    second_reader.start_next_epoch().unwrap();
    assert_eq!(read_epoch(&mut second_reader), epochs[1]);
}

#[test]
fn several_epochs_in_plain_order_are_the_same() {
    let rows = make_rows(1500, 60);
    let test_file = TestFile::with_rows("plain_epochs", &rows, SMALL_BLOCK_SIZE);
    let mut training_reader =
        read_training(test_file.path(), get_options(SMALL_BUDGET, None)).unwrap();
    for _ in 0..3 {
        assert_eq!(read_epoch(&mut training_reader), rows);
        training_reader.start_next_epoch().unwrap();
    }
}

#[test]
fn opening_decompresses_nothing() {
    let rows = make_rows(2000, 60);
    let test_file = TestFile::with_rows("lazy", &rows, SMALL_BLOCK_SIZE);
    let mut training_reader =
        read_training(test_file.path(), get_options(SMALL_BUDGET, Some(1))).unwrap();
    std::thread::sleep(Duration::from_millis(50));
    assert_eq!(training_reader.memory_in_use(), 0);
    assert_eq!(training_reader.peak_memory_in_use(), 0);
    assert!(training_reader.next_row().unwrap().is_some());
    assert!(training_reader.memory_in_use() > 0);
}

#[test]
fn memory_never_goes_over_the_budget() {
    let rows = make_rows(20000, 60);
    let test_file = TestFile::with_rows("budget", &rows, SMALL_BLOCK_SIZE);
    for shuffle_seed in [None, Some(5)] {
        let options = ReadTrainingOptions {
            memory_budget: SMALL_BUDGET,
            thread_count: 8,
            shuffle_seed,
            ..Default::default()
        };
        let mut training_reader = read_training(test_file.path(), options).unwrap();
        assert_eq!(training_reader.memory_budget(), SMALL_BUDGET);
        let mut given_row_count = 0;
        for _ in 0..2 {
            while training_reader.next_row().unwrap().is_some() {
                given_row_count += 1;
                assert!(training_reader.memory_in_use() <= SMALL_BUDGET);
            }
            assert_eq!(training_reader.memory_in_use(), 0);
            training_reader.start_next_epoch().unwrap();
        }
        assert_eq!(given_row_count, 2 * rows.len());
        assert!(training_reader.peak_memory_in_use() <= SMALL_BUDGET);
        assert!(training_reader.peak_memory_in_use() > SMALL_BUDGET / 2);
    }
}

#[test]
fn memory_stays_under_the_budget_when_an_epoch_is_cut() {
    let rows = make_rows(20000, 60);
    let test_file = TestFile::with_rows("cut", &rows, SMALL_BLOCK_SIZE);
    let mut training_reader =
        read_training(test_file.path(), get_options(SMALL_BUDGET, Some(9))).unwrap();
    for _ in 0..20 {
        for _ in 0..300 {
            assert!(training_reader.next_row().unwrap().is_some());
        }
        training_reader.start_next_epoch().unwrap();
    }
    let last_epoch = read_epoch(&mut training_reader);
    assert_eq!(sort_rows_by_file_order(last_epoch), rows);
    assert!(training_reader.peak_memory_in_use() <= SMALL_BUDGET);
}

#[test]
fn batches_give_every_row_exactly_once() {
    let rows = make_rows(3001, 60);
    let test_file = TestFile::with_rows("batches", &rows, SMALL_BLOCK_SIZE);
    for shuffle_seed in [None, Some(21)] {
        let options = get_options(SMALL_BUDGET, shuffle_seed);
        let mut training_reader = read_training(test_file.path(), options).unwrap();
        let batches = read_epoch_in_batches(&mut training_reader, 64);
        assert_eq!(batches.len(), 47);
        assert!(batches[..46].iter().all(|batch| batch.row_count() == 64));
        assert_eq!(batches[46].row_count(), 57);
        assert_eq!(training_reader.memory_in_use(), 0);
        assert!(training_reader.peak_memory_in_use() <= SMALL_BUDGET);
        let batch_rows = get_rows_of_batches(&batches);
        assert_eq!(sort_rows_by_file_order(batch_rows), rows);
    }
}

#[test]
fn a_batch_holds_its_rows_as_one_token_list_with_bounds() {
    let rows = make_rows(10, 20);
    let test_file = TestFile::with_rows("bounds", &rows, SMALL_BLOCK_SIZE);
    let mut training_reader =
        read_training(test_file.path(), get_options(SMALL_BUDGET, None)).unwrap();
    let mut batch = Batch::new();
    training_reader.fill_batch(&mut batch, 4).unwrap();
    assert_eq!(batch.row_count(), 4);
    assert_eq!(batch.bounds().len(), 9);
    assert_eq!(batch.bounds()[0], 0);
    assert_eq!(batch.bounds()[8], batch.token_count());
    let mut expected_tokens = Vec::new();
    for row in &rows[..4] {
        expected_tokens.extend_from_slice(&row.input);
        expected_tokens.extend_from_slice(&row.output);
    }
    assert_eq!(batch.tokens(), expected_tokens);
    training_reader.fill_batch(&mut batch, 4).unwrap();
    assert_eq!(batch.get_input(0), rows[4].input);
    assert_eq!(batch.get_output(3), rows[7].output);
    training_reader.fill_batch(&mut batch, 4).unwrap();
    assert_eq!(batch.row_count(), 2);
    training_reader.fill_batch(&mut batch, 4).unwrap();
    assert!(batch.is_empty());
    assert!(training_reader.next_batch(4).unwrap().is_none());
}

#[test]
fn an_early_drop_does_not_hang() {
    let rows = make_rows(20000, 60);
    let test_file = TestFile::with_rows("drop", &rows, SMALL_BLOCK_SIZE);
    let path = test_file.path().to_owned();
    run_with_time_limit(move || {
        for shuffle_seed in [None, Some(2)] {
            for rows_to_read in [0, 1, 500] {
                let options = get_options(SMALL_BUDGET, shuffle_seed);
                let mut training_reader = read_training(&path, options).unwrap();
                for _ in 0..rows_to_read {
                    assert!(training_reader.next_row().unwrap().is_some());
                }
            }
        }
    });
}

#[test]
fn a_file_with_zero_rows_gives_no_row() {
    let test_file = TestFile::with_rows("zero", &[], SMALL_BLOCK_SIZE);
    for shuffle_seed in [None, Some(4)] {
        let options = get_options(SMALL_BUDGET, shuffle_seed);
        let mut training_reader = read_training(test_file.path(), options).unwrap();
        assert_eq!(training_reader.row_count(), 0);
        assert!(training_reader.next_row().unwrap().is_none());
        assert!(training_reader.next_batch(8).unwrap().is_none());
        training_reader.start_next_epoch().unwrap();
        assert!(training_reader.next_row().unwrap().is_none());
        assert_eq!(training_reader.memory_in_use(), 0);
    }
}

#[test]
fn a_file_with_one_block_only_works() {
    let rows = make_rows(40, 20);
    let test_file = TestFile::with_rows("one_block", &rows, 1024 * 1024);
    let mut plain_reader =
        read_training(test_file.path(), get_options(SMALL_BUDGET, None)).unwrap();
    assert_eq!(plain_reader.block_count(), 1);
    assert_eq!(read_epoch(&mut plain_reader), rows);
    let mut shuffle_reader =
        read_training(test_file.path(), get_options(SMALL_BUDGET, Some(6))).unwrap();
    for _ in 0..2 {
        let shuffled_rows = read_epoch(&mut shuffle_reader);
        assert_ne!(shuffled_rows, rows);
        assert_eq!(sort_rows_by_file_order(shuffled_rows), rows);
        shuffle_reader.start_next_epoch().unwrap();
    }
}

#[test]
fn rows_bigger_than_the_budget_still_work() {
    let rows = make_rows(60, 5000);
    let test_file = TestFile::with_rows("big_rows", &rows, SMALL_BLOCK_SIZE);
    let path = test_file.path().to_owned();
    run_with_time_limit(move || {
        for shuffle_seed in [None, Some(8)] {
            let options = get_options(1024, shuffle_seed);
            let mut training_reader = read_training(&path, options).unwrap();
            for _ in 0..2 {
                let epoch_rows = read_epoch(&mut training_reader);
                assert_eq!(sort_rows_by_file_order(epoch_rows), rows);
                training_reader.start_next_epoch().unwrap();
            }
        }
    });
}

#[test]
fn single_rows_of_one_block_are_read_through_the_block_cache() {
    let rows = make_rows(3000, 60);
    let test_file = TestFile::with_rows("cache", &rows, SMALL_BLOCK_SIZE);
    let reader = parse_tokn(test_file.path(), ParseToknOptions::default()).unwrap();
    for row_index in (0..rows.len()).rev().step_by(7) {
        let neighbour = row_index.saturating_sub(1);
        for index in [row_index, neighbour] {
            let row = reader.read_row(index as u64).unwrap();
            assert_eq!(row.input, rows[index].input);
            assert_eq!(row.output, rows[index].output);
        }
    }
}

fn damage_a_middle_block(path: &Path) -> usize {
    const FRAME_HEADER_SIZE: usize = 48;
    let mut bytes = std::fs::read(path).unwrap();
    let rows_frame_starts: Vec<usize> = bytes
        .windows(5)
        .enumerate()
        .filter(|(_, window)| *window == b"tknf\x02")
        .map(|(start, _)| start)
        .collect();
    let middle_frame_start = rows_frame_starts[rows_frame_starts.len() / 2];
    bytes[middle_frame_start + FRAME_HEADER_SIZE] ^= 0xFF;
    std::fs::write(path, bytes).unwrap();
    let reader = parse_tokn(path, ParseToknOptions::default()).unwrap();
    let damaged_block = (0..reader.block_count())
        .find(|&block_index| reader.read_block(block_index).is_err())
        .unwrap();
    assert!(damaged_block > 0);
    damaged_block
}

#[test]
fn a_damaged_block_in_a_batch_gives_the_gathered_rows_then_the_error() {
    let rows = make_rows(3000, 60);
    let test_file = TestFile::with_rows("damaged_batch", &rows, SMALL_BLOCK_SIZE);
    let damaged_block = damage_a_middle_block(test_file.path());
    let reader = parse_tokn(test_file.path(), ParseToknOptions::default()).unwrap();
    let last_good_block = reader.read_block(damaged_block - 1).unwrap();
    let first_damaged_row = last_good_block.first_row() as usize + last_good_block.row_count();
    let mut training_reader =
        read_training(test_file.path(), get_options(SMALL_BUDGET, None)).unwrap();
    let batch = training_reader.next_batch(rows.len()).unwrap().unwrap();
    assert_eq!(get_rows_of_batches(&[batch]), rows[..first_damaged_row]);
    assert!(training_reader.next_batch(rows.len()).is_err());
    assert!(training_reader.next_batch(rows.len()).unwrap().is_some());
}

#[test]
fn a_new_batch_starts_with_the_capacity_of_the_last_one() {
    let rows: Vec<TestRow> = (0..2000u16)
        .map(|row_index| TestRow {
            input: vec![row_index; 3],
            output: vec![row_index; 2],
        })
        .collect();
    let test_file = TestFile::with_rows("batch_capacity", &rows, SMALL_BLOCK_SIZE);
    let mut training_reader =
        read_training(test_file.path(), get_options(SMALL_BUDGET, None)).unwrap();
    let batches = read_epoch_in_batches(&mut training_reader, 100);
    for batch in batches.into_iter().skip(1) {
        let (tokens, bounds) = batch.into_tokens_and_bounds();
        assert_eq!(tokens.capacity(), 500);
        assert_eq!(bounds.capacity(), 201);
    }
}

#[test]
fn many_cut_epochs_never_lose_a_wakeup() {
    let rows = make_rows(3000, 60);
    let test_file = TestFile::with_rows("cut_epochs", &rows, SMALL_BLOCK_SIZE);
    let path = test_file.path().to_owned();
    run_with_time_limit(move || {
        let mut training_reader = read_training(&path, get_options(SMALL_BUDGET, Some(3))).unwrap();
        for epoch in 0..300 {
            for _ in 0..(epoch % 7) * 50 {
                training_reader.next_row().unwrap();
            }
            training_reader.start_next_epoch().unwrap();
        }
        assert_eq!(
            sort_rows_by_file_order(read_epoch(&mut training_reader)),
            rows
        );
    });
}
