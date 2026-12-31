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
    wanted_position: Option<usize>,
    memory_in_use: usize,
    peak_memory_in_use: usize,
    is_closed: bool,
    #[cfg(test)]
    wasted_wakeup_count: usize,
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
                self.wake_worker_if_work_is_left(&state);
                return Some(claim);
            }
            state = self.wait(&self.work_is_ready, state);
        }
    }

    fn find_claimable_block(&self, state: &ReadAheadState) -> Option<usize> {
        let block_index = *state.block_order.get(state.next_position)?;
        let decoding_size = self.block_memory[block_index].decoding_size;
        let has_room = state.memory_in_use + decoding_size <= self.memory_budget;
        (has_room || state.memory_in_use == 0).then_some(block_index)
    }

    fn try_to_claim(&self, state: &mut ReadAheadState) -> Option<BlockClaim> {
        let block_index = self.find_claimable_block(state)?;
        let position = state.next_position;
        let decoding_size = self.block_memory[block_index].decoding_size;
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

    fn wake_worker_if_work_is_left(&self, state: &ReadAheadState) {
        if self.find_claimable_block(state).is_some() {
            self.work_is_ready.notify_one();
        }
    }

    fn add_ready_block(&self, claim: BlockClaim, block: Result<Block>) {
        let memory = self.block_memory[claim.block_index];
        let mut state = self.lock_state();
        let is_current_epoch = state.epoch_id == claim.epoch_id;
        if is_current_epoch {
            state.memory_in_use -= memory.decoding_size - memory.ready_size;
            state.ready_blocks.insert(claim.position, block);
        } else {
            state.memory_in_use -= memory.decoding_size;
        }
        let is_wanted = is_current_epoch && state.wanted_position == Some(claim.position);
        self.wake_worker_if_work_is_left(&state);
        drop(state);
        if is_wanted {
            self.block_is_ready.notify_one();
        }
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
                state.wanted_position = None;
                return block;
            }
            state.wanted_position = Some(position);
            state = self.shared.wait(&self.shared.block_is_ready, state);
            #[cfg(test)]
            if !state.ready_blocks.contains_key(&position) {
                state.wasted_wakeup_count += 1;
            }
        }
    }

    #[cfg(test)]
    pub(crate) fn wasted_wakeup_count(&self) -> usize {
        self.shared.lock_state().wasted_wakeup_count
    }

    pub(crate) fn release_memory(&self, memory_size: usize) {
        if memory_size == 0 {
            return;
        }
        let mut state = self.shared.lock_state();
        state.memory_in_use -= memory_size;
        self.shared.wake_worker_if_work_is_left(&state);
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
            let thread = spawn_thread(Arc::clone(&self.shared))?;
            self.threads.push(thread);
        }
        Ok(())
    }
}

fn spawn_thread(shared: Arc<SharedReadAhead>) -> std::io::Result<JoinHandle<()>> {
    #[cfg(test)]
    if spawn_failures::take_one() {
        return Err(std::io::Error::other("a thread could not be started"));
    }
    std::thread::Builder::new()
        .name("tokn read ahead".to_owned())
        .spawn(move || read_blocks_ahead(shared))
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

#[cfg(test)]
pub(crate) mod spawn_failures {
    use std::cell::Cell;

    thread_local! {
        static FAILURE_COUNT: Cell<usize> = const { Cell::new(0) };
    }

    pub(crate) fn set(failure_count: usize) {
        FAILURE_COUNT.set(failure_count);
    }

    pub(crate) fn take_one() -> bool {
        let failure_count = FAILURE_COUNT.get();
        FAILURE_COUNT.set(failure_count.saturating_sub(1));
        failure_count > 0
    }
}
