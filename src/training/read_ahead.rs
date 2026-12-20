use std::collections::HashMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::{Arc, Condvar, Mutex, MutexGuard, PoisonError};
use std::thread::JoinHandle;

use crate::block::Block;
use crate::error::{Error, Result};
use crate::reader::Reader;
use crate::training::block_memory::BlockMemory;

struct BlockClaim {
    epoch_id: u64,
    position: usize,
    block_index: usize,
}

#[derive(Default)]
struct ReadAheadState {
    epoch_id: u64,
    block_order: Arc<[usize]>,
    next_position: usize,
    ready_blocks: HashMap<usize, Result<Block>>,
    memory_in_use: usize,
    peak_memory_in_use: usize,
    is_closed: bool,
}

struct SharedReadAhead {
    reader: Arc<Reader>,
    block_memory: Arc<[BlockMemory]>,
    memory_budget: usize,
    state: Mutex<ReadAheadState>,
    work_is_ready: Condvar,
    block_is_ready: Condvar,
}

impl SharedReadAhead {
    fn lock_state(&self) -> MutexGuard<'_, ReadAheadState> {
        self.state.lock().unwrap_or_else(PoisonError::into_inner)
    }

    fn wait<'lock>(
        &self,
        signal: &Condvar,
        state: MutexGuard<'lock, ReadAheadState>,
    ) -> MutexGuard<'lock, ReadAheadState> {
        signal.wait(state).unwrap_or_else(PoisonError::into_inner)
    }

    fn claim_next_block(&self) -> Option<BlockClaim> {
        let mut state = self.lock_state();
        loop {
            if state.is_closed {
                return None;
            }
            if let Some(claim) = self.try_to_claim(&mut state) {
                return Some(claim);
            }
            state = self.wait(&self.work_is_ready, state);
        }
    }

    fn try_to_claim(&self, state: &mut ReadAheadState) -> Option<BlockClaim> {
        let position = state.next_position;
        let block_index = *state.block_order.get(position)?;
        let decoding_size = self.block_memory[block_index].decoding_size;
        let has_room = state.memory_in_use + decoding_size <= self.memory_budget;
        if !has_room && state.memory_in_use != 0 {
            return None;
        }
        state.next_position += 1;
        state.memory_in_use += decoding_size;
        state.peak_memory_in_use = state.peak_memory_in_use.max(state.memory_in_use);
        Some(BlockClaim {
            epoch_id: state.epoch_id,
            position,
            block_index,
        })
    }

    fn read_block(&self, block_index: usize) -> Result<Block> {
        catch_unwind(AssertUnwindSafe(|| self.reader.read_block(block_index)))
            .unwrap_or_else(|_| Err(Error::damaged("a block could not be read")))
    }

    fn add_ready_block(&self, claim: BlockClaim, block: Result<Block>) {
        let memory = self.block_memory[claim.block_index];
        let mut state = self.lock_state();
        if state.epoch_id == claim.epoch_id {
            state.memory_in_use -= memory.decoding_size - memory.ready_size;
            state.ready_blocks.insert(claim.position, block);
        } else {
            state.memory_in_use -= memory.decoding_size;
        }
        drop(state);
        self.block_is_ready.notify_all();
        self.work_is_ready.notify_all();
    }

    fn release_ready_blocks(&self, state: &mut ReadAheadState) {
        let block_order = Arc::clone(&state.block_order);
        for (position, _) in state.ready_blocks.drain() {
            state.memory_in_use -= self.block_memory[block_order[position]].ready_size;
        }
    }
}

fn read_blocks_ahead(shared: Arc<SharedReadAhead>) {
    while let Some(claim) = shared.claim_next_block() {
        let block = shared.read_block(claim.block_index);
        shared.add_ready_block(claim, block);
    }
}

pub(crate) struct ReadAhead {
    shared: Arc<SharedReadAhead>,
    thread_count: usize,
    threads: Vec<JoinHandle<()>>,
}

impl ReadAhead {
    pub(crate) fn new(
        reader: Arc<Reader>,
        block_memory: Arc<[BlockMemory]>,
        memory_budget: usize,
        thread_count: usize,
    ) -> Self {
        let shared = Arc::new(SharedReadAhead {
            reader,
            block_memory,
            memory_budget,
            state: Mutex::new(ReadAheadState::default()),
            work_is_ready: Condvar::new(),
            block_is_ready: Condvar::new(),
        });
        Self {
            shared,
            thread_count,
            threads: Vec::new(),
        }
    }

    pub(crate) fn start_epoch(&mut self, block_order: Arc<[usize]>) -> Result<()> {
        let block_count = block_order.len();
        let mut state = self.shared.lock_state();
        self.shared.release_ready_blocks(&mut state);
        state.epoch_id += 1;
        state.block_order = block_order;
        state.next_position = 0;
        drop(state);
        self.shared.work_is_ready.notify_all();
        self.start_threads(block_count)
    }

    pub(crate) fn take_block(&self, position: usize) -> Result<Block> {
        let mut state = self.shared.lock_state();
        loop {
            if let Some(block) = state.ready_blocks.remove(&position) {
                return block;
            }
            state = self.shared.wait(&self.shared.block_is_ready, state);
        }
    }

    pub(crate) fn release_memory(&self, memory_size: usize) {
        if memory_size == 0 {
            return;
        }
        self.shared.lock_state().memory_in_use -= memory_size;
        self.shared.work_is_ready.notify_all();
    }

    pub(crate) fn memory_in_use(&self) -> usize {
        self.shared.lock_state().memory_in_use
    }

    pub(crate) fn peak_memory_in_use(&self) -> usize {
        self.shared.lock_state().peak_memory_in_use
    }

    fn start_threads(&mut self, block_count: usize) -> Result<()> {
        let wanted_thread_count = self.thread_count.min(block_count);
        while self.threads.len() < wanted_thread_count {
            let shared = Arc::clone(&self.shared);
            let thread = std::thread::Builder::new()
                .name("tokn read ahead".to_owned())
                .spawn(move || read_blocks_ahead(shared))?;
            self.threads.push(thread);
        }
        Ok(())
    }
}

impl Drop for ReadAhead {
    fn drop(&mut self) {
        self.shared.lock_state().is_closed = true;
        self.shared.work_is_ready.notify_all();
        for thread in self.threads.drain(..) {
            let _ = thread.join();
        }
    }
}
