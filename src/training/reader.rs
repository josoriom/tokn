use std::fmt;
use std::path::Path;
use std::sync::Arc;

use crate::error::{Error, Result};
use crate::options::ParseToknOptions;
use crate::reader::{Reader, parse_tokn};
use crate::training::batch::Batch;
use crate::training::block_memory::{BlockMemory, find_block_memory};
use crate::training::options::ReadTrainingOptions;
use crate::training::random_numbers::RandomNumbers;
use crate::training::read_ahead::ReadAhead;
use crate::training::window::{RowSlot, TrainingRow, Window};

pub struct TrainingReader {
    reader: Arc<Reader>,
    block_memory: Arc<[BlockMemory]>,
    read_ahead: ReadAhead,
    window: Window,
    window_budget: usize,
    memory_budget: usize,
    shuffle_seed: Option<u64>,
    random_numbers: Option<RandomNumbers>,
    block_order: Arc<[usize]>,
    next_position: usize,
    epoch: u64,
    epoch_is_started: bool,
    pending_error: Option<Error>,
    last_batch_size: (usize, usize),
}

impl fmt::Debug for TrainingReader {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter
            .debug_struct("TrainingReader")
            .field("row_count", &self.row_count())
            .field("epoch", &self.epoch)
            .field("memory_budget", &self.memory_budget)
            .finish_non_exhaustive()
    }
}

pub(crate) fn check_batch_row_count(row_count: usize) -> Result<()> {
    if row_count == 0 {
        return Err(Error::invalid_option("row_count must be 1 or more"));
    }
    Ok(())
}

pub fn read_training(
    path: impl AsRef<Path>,
    options: ReadTrainingOptions,
) -> Result<TrainingReader> {
    options.check()?;
    let reader = Arc::new(parse_tokn(path, ParseToknOptions::default())?);
    let block_memory: Arc<[BlockMemory]> = find_block_memory(&reader)?.into();
    let read_ahead = ReadAhead::new(
        Arc::clone(&reader),
        Arc::clone(&block_memory),
        options.memory_budget,
        options.thread_count,
    );
    Ok(TrainingReader {
        reader,
        block_memory,
        read_ahead,
        window: Window::default(),
        window_budget: get_window_budget(&options),
        memory_budget: options.memory_budget,
        shuffle_seed: options.shuffle_seed,
        random_numbers: None,
        block_order: Arc::default(),
        next_position: 0,
        epoch: 0,
        epoch_is_started: false,
        pending_error: None,
        last_batch_size: (0, 0),
    })
}

impl TrainingReader {
    pub fn row_count(&self) -> u64 {
        self.reader.row_count()
    }

    pub fn block_count(&self) -> usize {
        self.reader.block_count()
    }

    pub fn get_tokenizer(&self) -> &[u8] {
        self.reader.get_tokenizer()
    }

    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    pub fn memory_budget(&self) -> usize {
        self.memory_budget
    }

    pub fn memory_in_use(&self) -> usize {
        self.read_ahead.memory_in_use()
    }

    pub fn peak_memory_in_use(&self) -> usize {
        self.read_ahead.peak_memory_in_use()
    }

    pub fn next_row(&mut self) -> Result<Option<TrainingRow<'_>>> {
        let Some(row_slot) = self.take_next_row_slot()? else {
            return Ok(None);
        };
        Ok(self.window.get_row(row_slot))
    }

    pub fn fill_batch(&mut self, batch: &mut Batch, row_count: usize) -> Result<()> {
        check_batch_row_count(row_count)?;
        batch.clear();
        while batch.row_count() < row_count {
            let row_slot = match self.take_next_row_slot() {
                Ok(Some(row_slot)) => row_slot,
                Ok(None) => break,
                Err(error) if batch.is_empty() => return Err(error),
                Err(error) => {
                    self.pending_error = Some(error);
                    break;
                }
            };
            if let Some(row) = self.window.get_row(row_slot) {
                batch.add_row(row.input, row.output);
            }
        }
        self.release_finished_block();
        Ok(())
    }

    pub fn next_batch(&mut self, row_count: usize) -> Result<Option<Batch>> {
        let (token_count, bound_count) = self.last_batch_size;
        let mut batch = Batch::with_capacity(token_count, bound_count);
        self.fill_batch(&mut batch, row_count)?;
        self.last_batch_size = (batch.token_count(), batch.bounds().len());
        Ok((!batch.is_empty()).then_some(batch))
    }

    pub fn start_next_epoch(&mut self) -> Result<()> {
        self.release_finished_block();
        let released_memory = self.window.clear();
        self.read_ahead.release_memory(released_memory);
        self.epoch += 1;
        self.start_epoch()
    }

    fn start_epoch(&mut self) -> Result<()> {
        let mut block_order: Vec<usize> = (0..self.reader.block_count()).collect();
        self.random_numbers = self
            .shuffle_seed
            .map(|seed| RandomNumbers::new(seed, self.epoch));
        if let Some(random_numbers) = &mut self.random_numbers {
            random_numbers.shuffle(&mut block_order);
        }
        self.block_order = block_order.into();
        self.next_position = 0;
        self.epoch_is_started = false;
        self.read_ahead.start_epoch(Arc::clone(&self.block_order))?;
        self.epoch_is_started = true;
        Ok(())
    }

    fn take_next_row_slot(&mut self) -> Result<Option<RowSlot>> {
        if let Some(error) = self.pending_error.take() {
            return Err(error);
        }
        if !self.epoch_is_started {
            self.start_epoch()?;
        }
        self.release_finished_block();
        self.fill_window()?;
        let row_count = self.window.row_count();
        if row_count == 0 {
            return Ok(None);
        }
        let position = match &mut self.random_numbers {
            Some(random_numbers) => random_numbers.next_below(row_count),
            None => row_count - 1,
        };
        Ok(Some(self.window.take_row(position)))
    }

    fn fill_window(&mut self) -> Result<()> {
        while let Some(block_index) = self.block_order.get(self.next_position) {
            let ready_size = self.block_memory[*block_index].ready_size;
            if !self.window.has_room_for(ready_size, self.window_budget) {
                break;
            }
            let position = self.next_position;
            self.next_position += 1;
            match self.read_ahead.take_block(position) {
                Ok(block) => self.window.add_block(block, ready_size),
                Err(error) => {
                    self.read_ahead.release_memory(ready_size);
                    return Err(error);
                }
            }
        }
        Ok(())
    }

    fn release_finished_block(&mut self) {
        let released_memory = self.window.release_finished_block();
        self.read_ahead.release_memory(released_memory);
    }
}

fn get_window_budget(options: &ReadTrainingOptions) -> usize {
    match options.shuffle_seed {
        Some(_) => options.memory_budget / 2,
        None => 0,
    }
}
