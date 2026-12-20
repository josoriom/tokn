use super::byte_reader::ByteReader;
use super::pair::{MergeRule, Pair};
use super::{BYTE_TOKEN_COUNT, MAX_TOKEN_COUNT, Token, Tokenizer, TokenizerError};

const PLAIN_KIND: u8 = 0;
const SPECIAL_KIND: u8 = 1;

impl Tokenizer {
    pub fn to_bytes(&self) -> Vec<u8> {
        let mut output = Vec::new();
        output.extend_from_slice(&(self.tokens.len() as u32).to_le_bytes());
        output.extend_from_slice(&(self.merge_rules.len() as u32).to_le_bytes());
        for token in &self.tokens {
            write_token(token, &mut output);
        }
        for rule in &self.merge_rules {
            write_merge_rule(rule, &mut output);
        }
        output
    }

    pub fn from_bytes(input: &[u8]) -> Result<Self, TokenizerError> {
        let mut reader = ByteReader::new(input);
        let token_count = reader.read_u32()? as usize;
        let merge_rule_count = reader.read_u32()? as usize;
        if !(BYTE_TOKEN_COUNT..=MAX_TOKEN_COUNT).contains(&token_count) {
            return Err(TokenizerError::invalid_bytes(
                "the token count is out of range",
            ));
        }
        let mut tokenizer = Self::empty();
        for _ in 0..token_count {
            tokenizer.read_token(&mut reader)?;
        }
        for _ in 0..merge_rule_count {
            tokenizer.read_merge_rule(&mut reader)?;
        }
        reader.check_end()?;
        Ok(tokenizer)
    }

    fn read_token(&mut self, reader: &mut ByteReader) -> Result<(), TokenizerError> {
        let kind = reader.read_u8()?;
        let length = usize::from(reader.read_u16()?);
        let bytes = reader.read_bytes(length)?;
        if kind != PLAIN_KIND && kind != SPECIAL_KIND {
            return Err(TokenizerError::invalid_bytes("a token kind is unknown"));
        }
        if self.tokens.len() < BYTE_TOKEN_COUNT
            && (kind != PLAIN_KIND || bytes != [self.tokens.len() as u8])
        {
            return Err(TokenizerError::invalid_bytes(
                "the first 256 tokens must be the single bytes in order",
            ));
        }
        if self.token_ids.contains_key(bytes) {
            return Err(TokenizerError::invalid_bytes("a token is repeated"));
        }
        self.push_token(bytes, kind == SPECIAL_KIND)
            .map_err(|_| TokenizerError::invalid_bytes("a token is empty"))?;
        Ok(())
    }

    fn read_merge_rule(&mut self, reader: &mut ByteReader) -> Result<(), TokenizerError> {
        let pair = Pair {
            left: reader.read_u16()?,
            right: reader.read_u16()?,
        };
        let merged = reader.read_u16()?;
        if !self.is_plain(pair.left) || !self.is_plain(pair.right) || !self.is_plain(merged) {
            return Err(TokenizerError::invalid_bytes(
                "a merge rule uses a token that is missing or special",
            ));
        }
        if self.get_token(merged) != Some(&self.get_merged_bytes(pair)[..]) {
            return Err(TokenizerError::invalid_bytes(
                "a merged token is not its left token plus its right token",
            ));
        }
        if self.rule_positions.contains_key(&pair) {
            return Err(TokenizerError::invalid_bytes("a merge rule is repeated"));
        }
        self.add_merge_rule(pair, merged);
        Ok(())
    }
}

fn write_token(token: &Token, output: &mut Vec<u8>) {
    output.push(if token.is_special {
        SPECIAL_KIND
    } else {
        PLAIN_KIND
    });
    output.extend_from_slice(&(token.bytes.len() as u16).to_le_bytes());
    output.extend_from_slice(&token.bytes);
}

fn write_merge_rule(rule: &MergeRule, output: &mut Vec<u8>) {
    output.extend_from_slice(&rule.pair.left.to_le_bytes());
    output.extend_from_slice(&rule.pair.right.to_le_bytes());
    output.extend_from_slice(&rule.merged.to_le_bytes());
}
