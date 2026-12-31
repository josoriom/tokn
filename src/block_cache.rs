use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, PoisonError};

use crate::error::Result;

struct CachedBlock<Value> {
    block: Arc<Value>,
    last_used: u64,
}

struct CachedBlocks<Value> {
    blocks: HashMap<usize, CachedBlock<Value>>,
    use_count: u64,
}

impl<Value> CachedBlocks<Value> {
    fn next_use(&mut self) -> u64 {
        self.use_count += 1;
        self.use_count
    }

    fn remove_least_recently_used(&mut self) {
        let oldest = self
            .blocks
            .iter()
            .min_by_key(|(_, cached)| cached.last_used)
            .map(|(block_index, _)| *block_index);
        if let Some(block_index) = oldest {
            self.blocks.remove(&block_index);
        }
    }
}

pub(crate) struct BlockCache<Value> {
    cached_block_count: usize,
    cached: Mutex<CachedBlocks<Value>>,
    load_locks: Mutex<HashMap<usize, Arc<Mutex<()>>>>,
}

impl<Value> BlockCache<Value> {
    pub(crate) fn new(cached_block_count: usize) -> Self {
        Self {
            cached_block_count,
            cached: Mutex::new(CachedBlocks {
                blocks: HashMap::new(),
                use_count: 0,
            }),
            load_locks: Mutex::new(HashMap::new()),
        }
    }

    pub(crate) fn find_or_load(
        &self,
        block_index: usize,
        load: impl FnOnce() -> Result<Value>,
    ) -> Result<Arc<Value>> {
        if let Some(block) = self.find(block_index) {
            return Ok(block);
        }
        let load_lock = self.get_load_lock(block_index);
        let _loading = lock(&load_lock);
        let block = self.find_or_add(block_index, load);
        self.remove_load_lock(block_index);
        block
    }

    fn find_or_add(
        &self,
        block_index: usize,
        load: impl FnOnce() -> Result<Value>,
    ) -> Result<Arc<Value>> {
        if let Some(block) = self.find(block_index) {
            return Ok(block);
        }
        let block = Arc::new(load()?);
        self.add(block_index, Arc::clone(&block));
        Ok(block)
    }

    pub(crate) fn find(&self, block_index: usize) -> Option<Arc<Value>> {
        let mut cached = lock(&self.cached);
        let last_used = cached.next_use();
        let found = cached.blocks.get_mut(&block_index)?;
        found.last_used = last_used;
        Some(Arc::clone(&found.block))
    }

    pub(crate) fn add(&self, block_index: usize, block: Arc<Value>) {
        let mut cached = lock(&self.cached);
        if cached.blocks.contains_key(&block_index) {
            return;
        }
        if cached.blocks.len() >= self.cached_block_count {
            cached.remove_least_recently_used();
        }
        let last_used = cached.next_use();
        cached
            .blocks
            .insert(block_index, CachedBlock { block, last_used });
    }

    fn get_load_lock(&self, block_index: usize) -> Arc<Mutex<()>> {
        Arc::clone(lock(&self.load_locks).entry(block_index).or_default())
    }

    fn remove_load_lock(&self, block_index: usize) {
        lock(&self.load_locks).remove(&block_index);
    }
}

fn lock<Value>(mutex: &Mutex<Value>) -> MutexGuard<'_, Value> {
    mutex.lock().unwrap_or_else(PoisonError::into_inner)
}

#[cfg(test)]
mod tests {
    use std::sync::mpsc;
    use std::thread;
    use std::time::{Duration, Instant};

    use super::*;

    fn find_value(cache: &BlockCache<usize>, block_index: usize) -> Option<usize> {
        cache.find(block_index).map(|block| *block)
    }

    #[test]
    fn evicts_the_least_recently_used_block() {
        let cache = BlockCache::new(3);
        cache.add(0, Arc::new(10));
        cache.add(1, Arc::new(11));
        cache.add(2, Arc::new(12));
        assert_eq!(find_value(&cache, 0), Some(10));
        cache.add(3, Arc::new(13));
        assert_eq!(find_value(&cache, 1), None);
        assert_eq!(find_value(&cache, 2), Some(12));
        cache.add(4, Arc::new(14));
        assert_eq!(find_value(&cache, 0), None);
        assert_eq!(find_value(&cache, 2), Some(12));
        assert_eq!(find_value(&cache, 3), Some(13));
        assert_eq!(find_value(&cache, 4), Some(14));
    }

    #[test]
    fn adding_a_cached_block_keeps_the_first_value_and_its_age() {
        let cache = BlockCache::new(2);
        cache.add(0, Arc::new(10));
        cache.add(1, Arc::new(11));
        cache.add(0, Arc::new(20));
        cache.add(2, Arc::new(12));
        assert_eq!(find_value(&cache, 0), None);
        assert_eq!(find_value(&cache, 1), Some(11));
        assert_eq!(find_value(&cache, 2), Some(12));
    }

    #[test]
    fn keeps_only_one_block_when_the_limit_is_one() {
        let cache = BlockCache::new(1);
        cache.add(0, Arc::new(10));
        cache.add(1, Arc::new(11));
        assert_eq!(find_value(&cache, 0), None);
        assert_eq!(find_value(&cache, 1), Some(11));
    }

    #[test]
    fn a_failed_load_lets_the_next_load_run() {
        let cache: BlockCache<usize> = BlockCache::new(2);
        let failed = cache.find_or_load(0, || Err(crate::error::Error::damaged("load failed")));
        assert!(failed.is_err());
        let loaded = cache.find_or_load(0, || Ok(10)).unwrap();
        assert_eq!(*loaded, 10);
        assert!(lock(&cache.load_locks).is_empty());
    }

    fn loads_together(first_block: usize, second_block: usize) -> bool {
        let cache = BlockCache::new(2);
        let (second_started, first_waits) = mpsc::channel();
        let (first_started, second_waits) = mpsc::channel();
        let cache = &cache;
        thread::scope(|scope| {
            let first_load = scope.spawn(move || {
                cache.find_or_load(first_block, || {
                    first_started.send(()).unwrap();
                    Ok(first_waits.recv_timeout(Duration::from_secs(2)).is_ok())
                })
            });
            second_waits.recv().unwrap();
            let second_load = cache.find_or_load(second_block, || {
                second_started.send(()).unwrap();
                Ok(true)
            });
            second_load.unwrap();
            *first_load.join().unwrap().unwrap()
        })
    }

    #[test]
    fn different_blocks_load_at_the_same_time() {
        for second_block in 1..=64 {
            assert!(loads_together(0, second_block), "block {second_block}");
        }
    }

    #[test]
    fn finding_a_block_in_a_large_cache_is_fast() {
        let block_count = 100_000;
        let cache = BlockCache::new(block_count);
        for block_index in 0..block_count {
            cache.add(block_index, Arc::new(block_index));
        }
        let start = Instant::now();
        for block_index in 0..block_count {
            assert_eq!(find_value(&cache, block_index), Some(block_index));
        }
        assert!(start.elapsed() < Duration::from_secs(1));
    }
}
