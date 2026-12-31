use std::alloc::{Layout, alloc_zeroed};
use std::borrow::Cow;
use std::cell::RefCell;
use std::fs::File;
use std::io::{ErrorKind, Write};

use cosmoz::{Decoder, DecompressOptions, Encoder};

use crate::bytes::{get_range, get_u32, get_u64, put_u32, put_u64, to_usize};
use crate::error::{Error, Result};

pub(crate) const FRAME_HEADER_SIZE: usize = 48;
pub(crate) const FRAME_MAGIC: [u8; 4] = *b"tknf";
pub(crate) const TOKEN_WIDTH: u8 = 2;

const CODEC_RAW: u8 = 0;
const CODEC_ZSTD: u8 = 1;
const CHECKSUM_OFFSET: usize = FRAME_HEADER_SIZE - 4;
const MAX_ZSTD_EXPANSION: u64 = 32_768;

thread_local! {
    static DECODER: RefCell<Decoder> = RefCell::new(Decoder::new(&DecompressOptions::default()));
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum FrameKind {
    Tokenizer = 1,
    Rows = 2,
    Metadata = 3,
    Directory = 4,
}

impl FrameKind {
    fn from_code(code: u8) -> Result<Self> {
        match code {
            1 => Ok(FrameKind::Tokenizer),
            2 => Ok(FrameKind::Rows),
            3 => Ok(FrameKind::Metadata),
            4 => Ok(FrameKind::Directory),
            _ => Err(Error::damaged("unknown frame kind")),
        }
    }

    fn element_width(self) -> u8 {
        if self == FrameKind::Rows {
            TOKEN_WIDTH
        } else {
            0
        }
    }

    fn can_be_compressed(self) -> bool {
        matches!(self, FrameKind::Rows | FrameKind::Metadata)
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct FrameHeader {
    pub kind: FrameKind,
    pub element_width: u8,
    pub codec: u8,
    pub stored_size: u64,
    pub raw_size: u64,
    pub first_row: u64,
    pub row_count: u32,
    pub payload_checksum: u32,
}

impl FrameHeader {
    pub(crate) fn new(kind: FrameKind, first_row: u64, row_count: u32) -> Self {
        Self {
            kind,
            element_width: kind.element_width(),
            codec: CODEC_RAW,
            stored_size: 0,
            raw_size: 0,
            first_row,
            row_count,
            payload_checksum: 0,
        }
    }

    pub(crate) fn to_bytes(self) -> [u8; FRAME_HEADER_SIZE] {
        let mut bytes = [0u8; FRAME_HEADER_SIZE];
        bytes[..4].copy_from_slice(&FRAME_MAGIC);
        bytes[4] = self.kind as u8;
        bytes[5] = self.element_width;
        bytes[6] = self.codec;
        put_u64(&mut bytes, 8, self.stored_size);
        put_u64(&mut bytes, 16, self.raw_size);
        put_u64(&mut bytes, 24, self.first_row);
        put_u32(&mut bytes, 32, self.row_count);
        put_u32(&mut bytes, 40, self.payload_checksum);
        let checksum = crc32fast::hash(&bytes[..CHECKSUM_OFFSET]);
        put_u32(&mut bytes, CHECKSUM_OFFSET, checksum);
        bytes
    }

    pub(crate) fn from_bytes(bytes: &[u8]) -> Result<Self> {
        if bytes[..4] != FRAME_MAGIC {
            return Err(Error::damaged("frame signature not found"));
        }
        if crc32fast::hash(&bytes[..CHECKSUM_OFFSET]) != get_u32(bytes, CHECKSUM_OFFSET) {
            return Err(Error::ChecksumMismatch);
        }
        Ok(Self {
            kind: FrameKind::from_code(bytes[4])?,
            element_width: bytes[5],
            codec: bytes[6],
            stored_size: get_u64(bytes, 8),
            raw_size: get_u64(bytes, 16),
            first_row: get_u64(bytes, 24),
            row_count: get_u32(bytes, 32),
            payload_checksum: get_u32(bytes, 40),
        })
    }

    pub(crate) fn check_supported(&self) -> Result<()> {
        if self.element_width != self.kind.element_width() {
            return Err(Error::UnsupportedElementWidth(self.element_width));
        }
        match self.codec {
            CODEC_RAW if self.stored_size != self.raw_size => {
                Err(Error::damaged("raw payload size does not match its frame"))
            }
            CODEC_ZSTD if !self.kind.can_be_compressed() => {
                Err(Error::UnsupportedCodec(self.codec))
            }
            CODEC_ZSTD if self.raw_size > self.stored_size.saturating_mul(MAX_ZSTD_EXPANSION) => {
                Err(Error::damaged("payload is larger than zstd can produce"))
            }
            CODEC_RAW | CODEC_ZSTD => Ok(()),
            codec => Err(Error::UnsupportedCodec(codec)),
        }
    }
}

pub(crate) struct Frame<'file> {
    pub header: FrameHeader,
    pub stored_payload: &'file [u8],
}

impl<'file> Frame<'file> {
    pub(crate) fn find(file_bytes: &'file [u8], offset: u64) -> Result<Self> {
        let frame = Self::find_intact(file_bytes, offset)?;
        frame.header.check_supported()?;
        Ok(frame)
    }

    pub(crate) fn find_intact(file_bytes: &'file [u8], offset: u64) -> Result<Self> {
        let header_bytes = get_range(file_bytes, offset, FRAME_HEADER_SIZE as u64)?;
        let header = FrameHeader::from_bytes(header_bytes)?;
        let payload_offset = offset + FRAME_HEADER_SIZE as u64;
        let stored_payload = get_range(file_bytes, payload_offset, header.stored_size)?;
        Ok(Self {
            header,
            stored_payload,
        })
    }

    pub(crate) fn find_kind(file_bytes: &'file [u8], offset: u64, kind: FrameKind) -> Result<Self> {
        let frame = Self::find(file_bytes, offset)?;
        if frame.header.kind != kind {
            return Err(Error::damaged("frame is of another kind"));
        }
        Ok(frame)
    }

    pub(crate) fn find_tokenizer(file_bytes: &'file [u8], offset: u64) -> Result<Self> {
        let frame = Self::find_kind(file_bytes, offset, FrameKind::Tokenizer)?;
        frame.check_payload()?;
        Ok(frame)
    }

    pub(crate) fn size(&self) -> u64 {
        FRAME_HEADER_SIZE as u64 + self.header.stored_size
    }

    pub(crate) fn check_payload(&self) -> Result<()> {
        if crc32fast::hash(self.stored_payload) != self.header.payload_checksum {
            return Err(Error::ChecksumMismatch);
        }
        Ok(())
    }

    pub(crate) fn read_payload(&self) -> Result<Cow<'file, [u8]>> {
        self.check_payload()?;
        match self.header.codec {
            CODEC_RAW => Ok(Cow::Borrowed(self.stored_payload)),
            CODEC_ZSTD => Ok(Cow::Owned(self.decompress_payload()?)),
            codec => Err(Error::UnsupportedCodec(codec)),
        }
    }

    fn decompress_payload(&self) -> Result<Vec<u8>> {
        let mut payload = allocate_zeroed_bytes(to_usize(self.header.raw_size)?)?;
        let written = DECODER
            .with_borrow_mut(|decoder| decoder.decompress_into(self.stored_payload, &mut payload))
            .map_err(Error::decompress)?;
        if written != payload.len() {
            return Err(Error::damaged("payload size does not match its frame"));
        }
        Ok(payload)
    }
}

fn allocate_zeroed_bytes(size: usize) -> Result<Vec<u8>> {
    if size == 0 {
        return Ok(Vec::new());
    }
    let layout =
        Layout::array::<u8>(size).map_err(|_| Error::damaged("size does not fit in memory"))?;
    let bytes = unsafe { alloc_zeroed(layout) };
    if bytes.is_null() {
        return Err(Error::Io(ErrorKind::OutOfMemory.into()));
    }
    Ok(unsafe { Vec::from_raw_parts(bytes, size, size) })
}

pub(crate) fn add_compressed_frame(
    output: &mut Vec<u8>,
    mut header: FrameHeader,
    payload: &[u8],
    encoder: &mut Encoder,
) -> Result<()> {
    let frame_start = output.len();
    let payload_start = frame_start + FRAME_HEADER_SIZE;
    output.resize(
        payload_start + encoder.max_compressed_size(payload.len()),
        0,
    );
    let stored_size = encoder
        .compress_into(payload, &mut output[payload_start..])
        .map_err(Error::compress)?;
    output.truncate(payload_start + stored_size);
    header.codec = CODEC_ZSTD;
    header.stored_size = stored_size as u64;
    header.raw_size = payload.len() as u64;
    header.payload_checksum = crc32fast::hash(&output[payload_start..]);
    output[frame_start..payload_start].copy_from_slice(&header.to_bytes());
    Ok(())
}

pub(crate) fn write_raw_frame(
    file: &mut File,
    mut header: FrameHeader,
    payload_parts: &[&[u8]],
) -> Result<u64> {
    let mut checksum = crc32fast::Hasher::new();
    let mut payload_size = 0u64;
    for part in payload_parts {
        checksum.update(part);
        payload_size += part.len() as u64;
    }
    header.codec = CODEC_RAW;
    header.stored_size = payload_size;
    header.raw_size = payload_size;
    header.payload_checksum = checksum.finalize();
    file.write_all(&header.to_bytes())?;
    for part in payload_parts {
        file.write_all(part)?;
    }
    Ok(FRAME_HEADER_SIZE as u64 + payload_size)
}
