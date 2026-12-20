use crate::directory::RowLengths;

#[derive(Clone, Debug, Default, PartialEq, Eq)]
#[non_exhaustive]
pub struct Row {
    pub input: Vec<u16>,
    pub output: Vec<u16>,
}

pub(crate) fn get_block_memory_size(row_count: usize, token_count: usize) -> usize {
    token_count * size_of::<u16>() + (row_count * 2 + 1) * size_of::<usize>()
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    first_row: u64,
    tokens: Vec<u16>,
    bounds: Vec<usize>,
}

impl Block {
    pub(crate) fn new(
        first_row: u64,
        tokens: Vec<u16>,
        row_lengths: impl Iterator<Item = RowLengths>,
    ) -> Self {
        let mut bounds = Vec::with_capacity(row_lengths.size_hint().0 * 2 + 1);
        let mut position = 0usize;
        bounds.push(position);
        for lengths in row_lengths {
            position += lengths.input;
            bounds.push(position);
            position += lengths.output;
            bounds.push(position);
        }
        Self {
            first_row,
            tokens,
            bounds,
        }
    }

    pub fn first_row(&self) -> u64 {
        self.first_row
    }

    pub fn row_count(&self) -> usize {
        self.bounds.len() / 2
    }

    pub fn token_count(&self) -> usize {
        self.tokens.len()
    }

    pub fn get_input(&self, row_in_block: usize) -> &[u16] {
        let bound = row_in_block * 2;
        &self.tokens[self.bounds[bound]..self.bounds[bound + 1]]
    }

    pub fn get_output(&self, row_in_block: usize) -> &[u16] {
        let bound = row_in_block * 2;
        &self.tokens[self.bounds[bound + 1]..self.bounds[bound + 2]]
    }

    pub fn into_tokens_and_bounds(self) -> (Vec<u16>, Vec<usize>) {
        (self.tokens, self.bounds)
    }

    pub fn get_row(&self, row_in_block: usize) -> Row {
        Row {
            input: self.get_input(row_in_block).to_vec(),
            output: self.get_output(row_in_block).to_vec(),
        }
    }
}
