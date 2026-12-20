use super::Tokenizer;

impl Tokenizer {
    pub fn extends(&self, older: &Tokenizer) -> bool {
        self.tokens.starts_with(&older.tokens) && self.merge_rules.starts_with(&older.merge_rules)
    }
}
