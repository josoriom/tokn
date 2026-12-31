use std::collections::HashMap;

use super::chunks::Chunks;
use super::pair::Pair;
use super::pair_table::PairTable;
use super::special_tokens::TextPart;
use super::{DEFAULT_TOKEN_COUNT, MAX_TOKEN_COUNT, MAX_TOKEN_LENGTH, Tokenizer, TokenizerError};

const MIN_PAIR_COUNT: u64 = 2;

#[derive(Clone, Debug, PartialEq)]
pub struct TrainTokenizerOptions {
    pub token_count: usize,
}

impl Default for TrainTokenizerOptions {
    fn default() -> Self {
        Self {
            token_count: DEFAULT_TOKEN_COUNT,
        }
    }
}

impl TrainTokenizerOptions {
    fn check(&self) -> Result<(), TokenizerError> {
        if self.token_count > MAX_TOKEN_COUNT {
            return Err(TokenizerError::InvalidOption(format!(
                "token_count must be {MAX_TOKEN_COUNT} or less"
            )));
        }
        Ok(())
    }
}

impl Tokenizer {
    pub fn train<Text: AsRef<str>>(
        &mut self,
        texts: &[Text],
        options: TrainTokenizerOptions,
    ) -> Result<(), TokenizerError> {
        options.check()?;
        let mut pair_table = self.get_pair_table(texts);
        while self.tokens.len() < options.token_count {
            let Some(top_pair) = pair_table.find_top_pair() else {
                break;
            };
            if top_pair.count < MIN_PAIR_COUNT {
                break;
            }
            match self.find_or_add_merged_token(top_pair.pair)? {
                Some(merged) => {
                    self.add_merge_rule(top_pair.pair, merged);
                    pair_table.merge_pair(top_pair.pair, merged);
                }
                None => pair_table.remove_pair(top_pair.pair),
            }
        }
        Ok(())
    }

    fn find_or_add_merged_token(&mut self, pair: Pair) -> Result<Option<u16>, TokenizerError> {
        let merged_bytes = self.get_merged_bytes(pair);
        if merged_bytes.len() > MAX_TOKEN_LENGTH {
            return Ok(None);
        }
        match self.find_token_id(&merged_bytes) {
            Some(id) if self.is_special(id) => Ok(None),
            Some(id) => Ok(Some(id)),
            None => self.push_token(&merged_bytes, false).map(Some),
        }
    }

    fn get_pair_table<Text: AsRef<str>>(&self, texts: &[Text]) -> PairTable {
        let chunk_counts = self.count_chunks(texts);
        let mut words = Vec::with_capacity(chunk_counts.len());
        let mut word_counts = Vec::with_capacity(chunk_counts.len());
        for (chunk, count) in chunk_counts {
            let mut word = Vec::with_capacity(chunk.len());
            self.encode_chunk_into(chunk, &mut word);
            if word.len() > 1 {
                words.push(word);
                word_counts.push(count);
            }
        }
        PairTable::new(words, word_counts)
    }

    fn count_chunks<'text, Text: AsRef<str>>(
        &self,
        texts: &'text [Text],
    ) -> HashMap<&'text [u8], u64> {
        let mut chunk_counts = HashMap::new();
        for text in texts {
            self.split_at_special_tokens(text.as_ref().as_bytes(), |part| {
                if let TextPart::Plain(input) = part {
                    for chunk in Chunks::new(input) {
                        *chunk_counts.entry(chunk).or_insert(0) += 1;
                    }
                }
            });
        }
        chunk_counts
    }
}
