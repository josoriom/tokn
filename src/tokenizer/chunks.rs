pub(super) struct Chunks<'text> {
    input: &'text [u8],
    start: usize,
}

impl<'text> Chunks<'text> {
    pub(super) fn new(input: &'text [u8]) -> Self {
        Self { input, start: 0 }
    }
}

impl<'text> Iterator for Chunks<'text> {
    type Item = &'text [u8];

    fn next(&mut self) -> Option<Self::Item> {
        if self.start >= self.input.len() {
            return None;
        }
        let end = find_chunk_end(self.input, self.start);
        let chunk = &self.input[self.start..end];
        self.start = end;
        Some(chunk)
    }
}

fn find_chunk_end(input: &[u8], start: usize) -> usize {
    let next = start + 1;
    let next_is_word = input.get(next).is_some_and(|&byte| is_word_byte(byte));
    match input[start] {
        b' ' if next_is_word => find_run_end(input, next, is_word_byte),
        b' ' => find_run_end(input, next, is_space_byte),
        b'\t' => find_run_end(input, next, is_tab_byte),
        b'\n' => find_run_end(input, next, is_indent_byte),
        byte if is_word_byte(byte) => find_run_end(input, next, is_word_byte),
        byte if is_digit_byte(byte) => find_run_end(input, next, is_digit_byte),
        _ => next,
    }
}

fn find_run_end(input: &[u8], start: usize, is_in_run: fn(u8) -> bool) -> usize {
    input[start..]
        .iter()
        .position(|&byte| !is_in_run(byte))
        .map_or(input.len(), |length| start + length)
}

fn is_word_byte(byte: u8) -> bool {
    byte.is_ascii_alphabetic() || byte == b'_' || !byte.is_ascii()
}

fn is_digit_byte(byte: u8) -> bool {
    byte.is_ascii_digit()
}

fn is_space_byte(byte: u8) -> bool {
    byte == b' '
}

fn is_tab_byte(byte: u8) -> bool {
    byte == b'\t'
}

fn is_indent_byte(byte: u8) -> bool {
    byte == b' ' || byte == b'\t'
}
