use super::chunks::Chunks;
use super::pair::{MergeRule, Pair, merge_pair};
use super::special_tokens::TextPart;
use super::{Tokenizer, TokenizerError};

impl Tokenizer {
    pub fn encode(&self, text: &str) -> Vec<u16> {
        let mut output = Vec::with_capacity(text.len());
        self.split_at_special_tokens(text.as_bytes(), |part| match part {
            TextPart::Plain(input) => self.encode_plain_into(input, &mut output),
            TextPart::Special(id) => output.push(id),
        });
        output
    }

    pub fn encode_plain(&self, text: &str) -> Vec<u16> {
        let mut output = Vec::with_capacity(text.len());
        self.encode_plain_into(text.as_bytes(), &mut output);
        output
    }

    pub fn decode(&self, ids: &[u16]) -> Result<String, TokenizerError> {
        String::from_utf8(self.decode_bytes(ids)?).map_err(|_| TokenizerError::InvalidText)
    }

    pub fn decode_bytes(&self, ids: &[u16]) -> Result<Vec<u8>, TokenizerError> {
        let mut output = Vec::with_capacity(ids.len() * 2);
        for &id in ids {
            let token = self
                .get_token(id)
                .ok_or(TokenizerError::UnknownTokenId(id))?;
            output.extend_from_slice(token);
        }
        Ok(output)
    }

    fn encode_plain_into(&self, input: &[u8], output: &mut Vec<u16>) {
        for chunk in Chunks::new(input) {
            self.encode_chunk_into(chunk, output);
        }
    }

    pub(super) fn encode_chunk_into(&self, chunk: &[u8], output: &mut Vec<u16>) {
        let chunk_start = output.len();
        output.extend(chunk.iter().map(|&byte| u16::from(byte)));
        if chunk.len() > 1 && !self.merge_rules.is_empty() {
            self.apply_merge_rules(output, chunk_start);
        }
    }

    fn apply_merge_rules(&self, tokens: &mut Vec<u16>, start: usize) {
        while let Some(rule) = self.find_first_rule(&tokens[start..]) {
            merge_pair(tokens, start, rule.pair, rule.merged);
        }
    }

    fn find_first_rule(&self, tokens: &[u16]) -> Option<MergeRule> {
        tokens
            .windows(2)
            .filter_map(|window| {
                self.rule_positions.get(&Pair {
                    left: window[0],
                    right: window[1],
                })
            })
            .min()
            .map(|&position| self.merge_rules[position as usize])
    }
}
