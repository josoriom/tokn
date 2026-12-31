use crate::error::{Error, Result};
use crate::frame::TOKEN_WIDTH;
use crate::shuffle::{shuffle_u32, unshuffle_u32};

pub(crate) const LENGTHS_SIZE_PER_ROW: usize = 8;

const TOKEN_SIZE: usize = TOKEN_WIDTH as usize;

pub(crate) fn get_payload_size(row_count: usize, token_count: usize) -> usize {
    row_count * LENGTHS_SIZE_PER_ROW + token_count * TOKEN_SIZE
}

#[derive(Default)]
pub(crate) struct PendingRows {
    lengths: Vec<u32>,
    tokens: Vec<u16>,
}

impl PendingRows {
    pub(crate) fn add_row(&mut self, input: &[u16], output: &[u16]) -> Result<()> {
        let input_length = u32::try_from(input.len()).map_err(|_| Error::RowTooLong)?;
        let output_length = u32::try_from(output.len()).map_err(|_| Error::RowTooLong)?;
        if self.row_count() == u32::MAX {
            return Err(Error::RowTooLong);
        }
        self.lengths.push(input_length);
        self.lengths.push(output_length);
        self.tokens.extend_from_slice(input);
        self.tokens.extend_from_slice(output);
        Ok(())
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.lengths.is_empty()
    }

    pub(crate) fn row_count(&self) -> u32 {
        (self.lengths.len() / 2) as u32
    }

    pub(crate) fn take_lengths(self) -> Vec<u32> {
        self.lengths
    }

    pub(crate) fn raw_size(&self) -> u64 {
        (self.lengths.len() * 4 + self.tokens.len() * TOKEN_SIZE) as u64
    }

    pub(crate) fn fill_payload(&self, payload: &mut Vec<u8>) {
        let lengths_size = self.lengths.len() * 4;
        payload.clear();
        payload.resize(self.raw_size() as usize, 0);
        let (lengths_part, tokens_part) = payload.split_at_mut(lengths_size);
        shuffle_u32(&self.lengths, lengths_part);
        for (token, token_bytes) in self
            .tokens
            .iter()
            .zip(tokens_part.as_chunks_mut::<TOKEN_SIZE>().0)
        {
            *token_bytes = token.to_le_bytes();
        }
    }
}

pub(crate) struct RowPayload<'payload> {
    lengths_part: &'payload [u8],
    tokens_part: &'payload [u8],
}

impl<'payload> RowPayload<'payload> {
    pub(crate) fn new(payload: &'payload [u8], row_count: u32) -> Result<Self> {
        let lengths_size = row_count as usize * LENGTHS_SIZE_PER_ROW;
        if payload.len() < lengths_size
            || !(payload.len() - lengths_size).is_multiple_of(TOKEN_SIZE)
        {
            return Err(Error::damaged(
                "row block size does not match its row count",
            ));
        }
        let (lengths_part, tokens_part) = payload.split_at(lengths_size);
        Ok(Self {
            lengths_part,
            tokens_part,
        })
    }

    pub(crate) fn token_count(&self) -> usize {
        self.tokens_part.len() / TOKEN_SIZE
    }

    pub(crate) fn read_lengths(&self) -> Result<Vec<u32>> {
        let mut lengths = Vec::with_capacity(self.lengths_part.len() / 4);
        unshuffle_u32(self.lengths_part, &mut lengths);
        let total: u64 = lengths.iter().map(|length| u64::from(*length)).sum();
        if total != self.token_count() as u64 {
            return Err(Error::damaged("row lengths do not match the token count"));
        }
        Ok(lengths)
    }

    pub(crate) fn read_all_tokens(&self) -> Vec<u16> {
        self.tokens_part
            .as_chunks::<TOKEN_SIZE>()
            .0
            .iter()
            .map(|token_bytes| u16::from_le_bytes(*token_bytes))
            .collect()
    }
}
