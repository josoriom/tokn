#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Batch {
    tokens: Vec<u16>,
    bounds: Vec<usize>,
}

impl Default for Batch {
    fn default() -> Self {
        Self {
            tokens: Vec::new(),
            bounds: vec![0],
        }
    }
}

impl Batch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn row_count(&self) -> usize {
        self.bounds.len() / 2
    }

    pub fn is_empty(&self) -> bool {
        self.row_count() == 0
    }

    pub fn token_count(&self) -> usize {
        self.tokens.len()
    }

    pub fn tokens(&self) -> &[u16] {
        &self.tokens
    }

    pub fn bounds(&self) -> &[usize] {
        &self.bounds
    }

    pub fn get_input(&self, row_in_batch: usize) -> &[u16] {
        let bound = row_in_batch * 2;
        &self.tokens[self.bounds[bound]..self.bounds[bound + 1]]
    }

    pub fn get_output(&self, row_in_batch: usize) -> &[u16] {
        let bound = row_in_batch * 2;
        &self.tokens[self.bounds[bound + 1]..self.bounds[bound + 2]]
    }

    pub fn into_tokens_and_bounds(self) -> (Vec<u16>, Vec<usize>) {
        (self.tokens, self.bounds)
    }

    pub(crate) fn with_capacity(token_count: usize, bound_count: usize) -> Self {
        let mut bounds = Vec::with_capacity(bound_count.max(1));
        bounds.push(0);
        Self {
            tokens: Vec::with_capacity(token_count),
            bounds,
        }
    }

    pub(crate) fn clear(&mut self) {
        self.tokens.clear();
        self.bounds.truncate(1);
    }

    pub(crate) fn add_row(&mut self, input: &[u16], output: &[u16]) {
        self.tokens.extend_from_slice(input);
        self.bounds.push(self.tokens.len());
        self.tokens.extend_from_slice(output);
        self.bounds.push(self.tokens.len());
    }
}
