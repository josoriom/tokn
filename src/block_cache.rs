use std::collections::VecDeque;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::block::Block;

struct CachedBlock {
    block_index: usize,
    block: Arc<Block>,
}

pub(crate) struct BlockCache {
    cached_block_count: usize,
    blocks: Mutex<VecDeque<CachedBlock>>,
}

impl BlockCache {
    pub(crate) fn new(cached_block_count: usize) -> Self {
        Self {
            cached_block_count,
            blocks: Mutex::new(VecDeque::new()),
        }
    }

    pub(crate) fn find(&self, block_index: usize) -> Option<Arc<Block>> {
        let mut blocks = self.lock_blocks();
        let position = blocks
            .iter()
            .position(|cached| cached.block_index == block_index)?;
        let cached = blocks.remove(position)?;
        let block = Arc::clone(&cached.block);
        blocks.push_front(cached);
        Some(block)
    }

    pub(crate) fn add(&self, block_index: usize, block: Arc<Block>) {
        let mut blocks = self.lock_blocks();
        if blocks
            .iter()
            .any(|cached| cached.block_index == block_index)
        {
            return;
        }
        blocks.truncate(self.cached_block_count - 1);
        blocks.push_front(CachedBlock { block_index, block });
    }

    fn lock_blocks(&self) -> MutexGuard<'_, VecDeque<CachedBlock>> {
        self.blocks.lock().unwrap_or_else(PoisonError::into_inner)
    }
}
