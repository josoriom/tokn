use std::cmp::Reverse;
use std::collections::BinaryHeap;

use super::pair::{Pair, PairMap, PairSet, has_pair, merge_pair};

pub(super) struct TopPair {
    pub(super) pair: Pair,
    pub(super) count: u64,
}

pub(super) struct PairTable {
    words: Vec<Vec<u16>>,
    word_counts: Vec<u64>,
    pair_counts: PairMap<u64>,
    pair_words: PairMap<Vec<u32>>,
    top_pairs: BinaryHeap<(u64, Reverse<Pair>)>,
    changed_pairs: PairSet,
}

impl PairTable {
    pub(super) fn new(words: Vec<Vec<u16>>, word_counts: Vec<u64>) -> Self {
        let mut pair_table = Self {
            words,
            word_counts,
            pair_counts: PairMap::default(),
            pair_words: PairMap::default(),
            top_pairs: BinaryHeap::new(),
            changed_pairs: PairSet::default(),
        };
        for word_id in 0..pair_table.words.len() {
            pair_table.add_word_pairs(word_id);
        }
        pair_table.save_changed_pairs();
        pair_table
    }

    pub(super) fn find_top_pair(&mut self) -> Option<TopPair> {
        while let Some((count, Reverse(pair))) = self.top_pairs.pop() {
            if self.pair_counts.get(&pair) == Some(&count) {
                return Some(TopPair { pair, count });
            }
        }
        None
    }

    pub(super) fn remove_pair(&mut self, pair: Pair) {
        self.pair_counts.remove(&pair);
        self.pair_words.remove(&pair);
    }

    pub(super) fn merge_pair(&mut self, pair: Pair, merged: u16) {
        let word_ids = self.pair_words.remove(&pair).unwrap_or_default();
        for word_id in word_ids {
            let word_id = word_id as usize;
            if has_pair(&self.words[word_id], pair) {
                self.remove_word_pairs(word_id);
                merge_pair(&mut self.words[word_id], 0, pair, merged);
                self.add_word_pairs(word_id);
            }
        }
        self.pair_counts.remove(&pair);
        self.changed_pairs.remove(&pair);
        self.save_changed_pairs();
    }

    fn remove_word_pairs(&mut self, word_id: usize) {
        let word_count = self.word_counts[word_id];
        for window in self.words[word_id].windows(2) {
            let pair = Pair {
                left: window[0],
                right: window[1],
            };
            if let Some(pair_count) = self.pair_counts.get_mut(&pair) {
                *pair_count = pair_count.saturating_sub(word_count);
            }
            self.changed_pairs.insert(pair);
        }
    }

    fn add_word_pairs(&mut self, word_id: usize) {
        let word_count = self.word_counts[word_id];
        for window in self.words[word_id].windows(2) {
            let pair = Pair {
                left: window[0],
                right: window[1],
            };
            *self.pair_counts.entry(pair).or_insert(0) += word_count;
            let word_ids = self.pair_words.entry(pair).or_default();
            if word_ids.last() != Some(&(word_id as u32)) {
                word_ids.push(word_id as u32);
            }
            self.changed_pairs.insert(pair);
        }
    }

    fn save_changed_pairs(&mut self) {
        for pair in self.changed_pairs.drain() {
            match self.pair_counts.get(&pair) {
                Some(&count) if count > 0 => self.top_pairs.push((count, Reverse(pair))),
                _ => {
                    self.pair_counts.remove(&pair);
                    self.pair_words.remove(&pair);
                }
            }
        }
    }
}
