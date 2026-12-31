use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::mpsc::channel;
use std::time::Duration;

use crate::options::{ParseToknOptions, WriteToknOptions};
use crate::reader::parse_tokn;
use crate::tokenizer::Tokenizer;
use crate::training::block_memory::find_block_memory;
use crate::training::options::ReadTrainingOptions;
use crate::training::read_ahead::{ReadAhead, spawn_failures};
use crate::training::reader::read_training;
use crate::writer::write_tokn;

const TIME_LIMIT: Duration = Duration::from_secs(20);

struct TestFile {
    path: PathBuf,
}

impl TestFile {
    fn new(name: &str, row_count: usize) -> Self {
        let file_name = format!("tokn_unit_{}_{}.tokn", std::process::id(), name);
        let path = std::env::temp_dir().join(file_name);
        let options = WriteToknOptions {
            block_size_limit: 4096,
            ..WriteToknOptions::default()
        };
        let tokenizer = Tokenizer::new().to_bytes();
        let mut writer = write_tokn(&path, &tokenizer, options).unwrap();
        for row_index in 0..row_count {
            let input: Vec<u16> = (0..20)
                .map(|position| ((row_index + position) % 256) as u16)
                .collect();
            writer.add_row(&input, &input, None).unwrap();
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
fn a_failed_thread_start_does_not_hang_the_next_call() {
    let test_file = TestFile::new("failed_start", 2000);
    let path = test_file.path().to_owned();
    run_with_time_limit(move || {
        let options = ReadTrainingOptions {
            memory_budget: 1024 * 1024,
            thread_count: 2,
            shuffle_seed: None,
        };
        let mut training_reader = read_training(&path, options).unwrap();
        spawn_failures::set(1);
        assert!(training_reader.next_row().is_err());
        assert!(training_reader.next_row().unwrap().is_some());
    });
}

#[test]
fn the_consumer_is_woken_only_for_the_block_it_waits_for() {
    let test_file = TestFile::new("wakeups", 6000);
    let reader = Arc::new(parse_tokn(test_file.path(), ParseToknOptions::default()).unwrap());
    let block_memory: Arc<[_]> = find_block_memory(&reader).unwrap().into();
    let block_count = reader.block_count();
    let mut read_ahead = ReadAhead::new(
        Arc::clone(&reader),
        Arc::clone(&block_memory),
        64 * 1024 * 1024,
        8,
    );
    for _ in 0..5 {
        let block_order: Arc<[usize]> = (0..block_count).collect();
        read_ahead.start_epoch(block_order).unwrap();
        for position in 0..block_count {
            read_ahead.take_block(position).unwrap();
            read_ahead.release_memory(block_memory[position].ready_size);
        }
    }
    assert_eq!(read_ahead.wasted_wakeup_count(), 0);
}
