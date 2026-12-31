use crate::error::{Error, Result};
use crate::shuffle::{shuffle_u32, unshuffle_u32};

const NO_METADATA: u32 = u32::MAX;

#[derive(Default)]
pub(crate) struct PendingMetadata {
    lengths: Vec<u32>,
    text: Vec<u8>,
    has_text: bool,
}

impl PendingMetadata {
    pub(crate) fn add_row(&mut self, metadata: Option<&str>) -> Result<()> {
        let length = match metadata {
            Some(text) => get_text_length(text)?,
            None => NO_METADATA,
        };
        if let Some(text) = metadata {
            self.text.extend_from_slice(text.as_bytes());
            self.has_text = true;
        }
        self.lengths.push(length);
        Ok(())
    }

    pub(crate) fn has_text(&self) -> bool {
        self.has_text
    }

    pub(crate) fn fill_payload(&self, payload: &mut Vec<u8>) {
        let lengths_size = self.lengths.len() * 4;
        payload.clear();
        payload.resize(lengths_size, 0);
        shuffle_u32(&self.lengths, payload);
        payload.extend_from_slice(&self.text);
    }
}

fn get_text_length(text: &str) -> Result<u32> {
    u32::try_from(text.len())
        .ok()
        .filter(|length| *length != NO_METADATA)
        .ok_or(Error::RowTooLong)
}

pub(crate) struct MetadataBlock {
    lengths: Vec<u32>,
    starts: Vec<usize>,
    text: Vec<u8>,
}

impl MetadataBlock {
    pub(crate) fn new(payload: &[u8], row_count: u32) -> Result<Self> {
        let lengths_size = row_count as usize * 4;
        if payload.len() < lengths_size {
            return Err(Error::damaged("metadata block is too small"));
        }
        let (lengths_part, text) = payload.split_at(lengths_size);
        let mut lengths = Vec::with_capacity(row_count as usize);
        unshuffle_u32(lengths_part, &mut lengths);
        let starts = find_text_starts(&lengths);
        let text_size = starts.last().copied().unwrap_or(0);
        if text_size != text.len() {
            return Err(Error::damaged("metadata text does not match its lengths"));
        }
        Ok(Self {
            lengths,
            starts,
            text: text.to_vec(),
        })
    }

    pub(crate) fn get_metadata(&self, row_in_block: usize) -> Result<Option<String>> {
        let length = self.lengths[row_in_block];
        if length == NO_METADATA {
            return Ok(None);
        }
        let start = self.starts[row_in_block];
        let bytes = &self.text[start..start + length as usize];
        let metadata =
            std::str::from_utf8(bytes).map_err(|_| Error::damaged("metadata is not valid text"))?;
        Ok(Some(metadata.to_owned()))
    }
}

fn find_text_starts(lengths: &[u32]) -> Vec<usize> {
    let mut starts = Vec::with_capacity(lengths.len() + 1);
    let mut position = 0usize;
    starts.push(position);
    for &length in lengths {
        if length != NO_METADATA {
            position += length as usize;
        }
        starts.push(position);
    }
    starts
}
