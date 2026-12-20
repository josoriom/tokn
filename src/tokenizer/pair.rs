use std::collections::{HashMap, HashSet};
use std::hash::{BuildHasherDefault, Hasher};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub(super) struct Pair {
    pub(super) left: u16,
    pub(super) right: u16,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct MergeRule {
    pub(super) pair: Pair,
    pub(super) merged: u16,
}

#[derive(Debug, Clone, Default)]
pub(super) struct PairHasher {
    state: u64,
}

impl Hasher for PairHasher {
    fn write(&mut self, input: &[u8]) {
        for &byte in input {
            self.state = (self.state << 8) | u64::from(byte);
        }
    }

    fn write_u16(&mut self, input: u16) {
        self.state = (self.state << 16) | u64::from(input);
    }

    fn finish(&self) -> u64 {
        let mixed = self.state.wrapping_mul(0x9E37_79B9_7F4A_7C15);
        mixed ^ (mixed >> 32)
    }
}

type PairHashBuilder = BuildHasherDefault<PairHasher>;
pub(super) type PairMap<Value> = HashMap<Pair, Value, PairHashBuilder>;
pub(super) type PairSet = HashSet<Pair, PairHashBuilder>;

pub(super) fn merge_pair(tokens: &mut Vec<u16>, start: usize, pair: Pair, merged: u16) {
    let mut read = start;
    let mut write = start;
    while read < tokens.len() {
        let is_pair =
            read + 1 < tokens.len() && tokens[read] == pair.left && tokens[read + 1] == pair.right;
        tokens[write] = if is_pair { merged } else { tokens[read] };
        read += if is_pair { 2 } else { 1 };
        write += 1;
    }
    tokens.truncate(write);
}

pub(super) fn has_pair(tokens: &[u16], pair: Pair) -> bool {
    tokens
        .windows(2)
        .any(|window| window[0] == pair.left && window[1] == pair.right)
}
