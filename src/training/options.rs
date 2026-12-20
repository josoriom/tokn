use std::thread::available_parallelism;

use crate::error::{Error, Result};

pub const DEFAULT_MEMORY_BUDGET: usize = 1024 * 1024 * 1024;

#[derive(Clone, Debug, PartialEq)]
pub struct ReadTrainingOptions {
    pub memory_budget: usize,
    pub thread_count: usize,
    pub shuffle_seed: Option<u64>,
}

impl Default for ReadTrainingOptions {
    fn default() -> Self {
        Self {
            memory_budget: DEFAULT_MEMORY_BUDGET,
            thread_count: available_parallelism().map_or(1, |count| count.get()),
            shuffle_seed: None,
        }
    }
}

impl ReadTrainingOptions {
    pub(crate) fn check(&self) -> Result<()> {
        if self.memory_budget == 0 {
            return Err(Error::invalid_option("memory_budget must be 1 or more"));
        }
        if self.thread_count == 0 {
            return Err(Error::invalid_option("thread_count must be 1 or more"));
        }
        Ok(())
    }
}
