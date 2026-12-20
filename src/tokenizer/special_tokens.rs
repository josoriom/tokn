use std::cmp::Reverse;

use super::Tokenizer;

pub(super) enum TextPart<'text> {
    Plain(&'text [u8]),
    Special(u16),
}

struct SpecialMatch {
    start: usize,
    end: usize,
    id: u16,
}

impl Tokenizer {
    pub(super) fn add_special_id(&mut self, id: u16) {
        let first_byte = self.tokens[usize::from(id)].bytes[0];
        self.special_first_bytes[usize::from(first_byte)] = true;
        self.special_ids.push(id);
        let tokens = &self.tokens;
        self.special_ids.sort_by_key(|&special_id| {
            (
                Reverse(tokens[usize::from(special_id)].bytes.len()),
                special_id,
            )
        });
    }

    pub(super) fn split_at_special_tokens<'text>(
        &self,
        input: &'text [u8],
        mut use_part: impl FnMut(TextPart<'text>),
    ) {
        let mut start = 0;
        while let Some(found) = self.find_special_token(input, start) {
            if found.start > start {
                use_part(TextPart::Plain(&input[start..found.start]));
            }
            use_part(TextPart::Special(found.id));
            start = found.end;
        }
        if start < input.len() {
            use_part(TextPart::Plain(&input[start..]));
        }
    }

    fn find_special_token(&self, input: &[u8], start: usize) -> Option<SpecialMatch> {
        if self.special_ids.is_empty() {
            return None;
        }
        (start..input.len()).find_map(|position| self.get_special_token_at(input, position))
    }

    fn get_special_token_at(&self, input: &[u8], position: usize) -> Option<SpecialMatch> {
        if !self.special_first_bytes[usize::from(input[position])] {
            return None;
        }
        let rest = &input[position..];
        self.special_ids.iter().find_map(|&id| {
            let token = &self.tokens[usize::from(id)].bytes;
            rest.starts_with(token).then(|| SpecialMatch {
                start: position,
                end: position + token.len(),
                id,
            })
        })
    }
}
