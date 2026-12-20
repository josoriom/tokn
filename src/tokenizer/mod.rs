mod byte_layout;
mod byte_reader;
mod chunks;
mod encoding;
mod error;
mod extension;
mod pair;
mod pair_table;
mod special_tokens;
mod training;

use std::collections::HashMap;

pub use error::TokenizerError;
use pair::{MergeRule, Pair, PairMap};
pub use training::TrainTokenizerOptions;

pub const MAX_TOKEN_COUNT: usize = 65_536;
pub const DEFAULT_TOKEN_COUNT: usize = 8192;

const MAX_TOKEN_LENGTH: usize = 65_535;

const BYTE_TOKEN_COUNT: usize = 256;

#[derive(Debug, Clone, PartialEq, Eq)]
struct Token {
    bytes: Box<[u8]>,
    is_special: bool,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Tokenizer {
    tokens: Vec<Token>,
    token_ids: HashMap<Box<[u8]>, u16>,
    special_ids: Vec<u16>,
    special_first_bytes: [bool; BYTE_TOKEN_COUNT],
    merge_rules: Vec<MergeRule>,
    rule_positions: PairMap<u32>,
}

impl Default for Tokenizer {
    fn default() -> Self {
        Self::new()
    }
}

impl Tokenizer {
    pub fn new() -> Self {
        let mut tokenizer = Self::empty();
        for byte in 0..=u8::MAX {
            tokenizer.push_byte_token(byte);
        }
        tokenizer
    }

    pub fn token_count(&self) -> usize {
        self.tokens.len()
    }

    pub fn get_token(&self, id: u16) -> Option<&[u8]> {
        self.tokens.get(usize::from(id)).map(|token| &*token.bytes)
    }

    pub fn find_token_id(&self, token: &[u8]) -> Option<u16> {
        self.token_ids.get(token).copied()
    }

    pub fn is_special(&self, id: u16) -> bool {
        self.tokens
            .get(usize::from(id))
            .is_some_and(|token| token.is_special)
    }

    pub fn add_token(&mut self, token: &[u8]) -> Result<u16, TokenizerError> {
        match self.find_token_id(token) {
            Some(id) => Ok(id),
            None => self.push_token(token, false),
        }
    }

    pub fn add_special_token(&mut self, name: &str) -> Result<u16, TokenizerError> {
        match self.find_token_id(name.as_bytes()) {
            Some(id) if self.is_special(id) => Ok(id),
            Some(_) => Err(TokenizerError::TokenIsNotSpecial),
            None => self.push_token(name.as_bytes(), true),
        }
    }

    fn empty() -> Self {
        Self {
            tokens: Vec::new(),
            token_ids: HashMap::new(),
            special_ids: Vec::new(),
            special_first_bytes: [false; BYTE_TOKEN_COUNT],
            merge_rules: Vec::new(),
            rule_positions: PairMap::default(),
        }
    }

    fn push_byte_token(&mut self, byte: u8) {
        let bytes: Box<[u8]> = Box::new([byte]);
        self.token_ids.insert(bytes.clone(), u16::from(byte));
        self.tokens.push(Token {
            bytes,
            is_special: false,
        });
    }

    fn push_token(&mut self, token: &[u8], is_special: bool) -> Result<u16, TokenizerError> {
        if token.is_empty() {
            return Err(TokenizerError::EmptyToken);
        }
        if token.len() > MAX_TOKEN_LENGTH {
            return Err(TokenizerError::TokenTooLong);
        }
        let id = u16::try_from(self.tokens.len()).map_err(|_| TokenizerError::TooManyTokens)?;
        let bytes: Box<[u8]> = token.into();
        self.token_ids.insert(bytes.clone(), id);
        self.tokens.push(Token { bytes, is_special });
        if is_special {
            self.add_special_id(id);
        }
        Ok(id)
    }

    fn add_merge_rule(&mut self, pair: Pair, merged: u16) {
        if self.rule_positions.contains_key(&pair) {
            return;
        }
        self.rule_positions
            .insert(pair, self.merge_rules.len() as u32);
        self.merge_rules.push(MergeRule { pair, merged });
    }

    fn get_merged_bytes(&self, pair: Pair) -> Vec<u8> {
        let left = &self.tokens[usize::from(pair.left)].bytes;
        let right = &self.tokens[usize::from(pair.right)].bytes;
        [&left[..], &right[..]].concat()
    }

    fn is_plain(&self, id: u16) -> bool {
        self.tokens
            .get(usize::from(id))
            .is_some_and(|token| !token.is_special)
    }
}
