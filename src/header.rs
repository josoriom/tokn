use crate::bytes::{get_u16, get_u32, get_u64, put_u16, put_u32, put_u64};
use crate::error::{Error, Result};
use crate::options::WriteToknOptions;

pub(crate) const HEADER_SIZE: usize = 128;
pub(crate) const FILE_MAGIC: [u8; 8] = *b"TOKN\0\0\0\0";
pub(crate) const FORMAT_VERSION: u16 = 1;

const CHECKSUM_OFFSET: usize = HEADER_SIZE - 4;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Header {
    pub compression_level: u8,
    pub block_size_limit: u64,
    pub tokenizer_offset: u64,
    pub directory_offset: u64,
    pub row_count: u64,
    pub block_count: u64,
    pub file_size: u64,
}

impl Header {
    pub(crate) fn new(options: &WriteToknOptions) -> Self {
        Self {
            compression_level: options.compression_level,
            block_size_limit: options.block_size_limit,
            ..Self::default()
        }
    }

    pub(crate) fn get_options(&self) -> WriteToknOptions {
        WriteToknOptions {
            block_size_limit: self.block_size_limit,
            compression_level: self.compression_level,
            ..WriteToknOptions::default()
        }
    }

    pub(crate) fn to_bytes(self) -> [u8; HEADER_SIZE] {
        let mut bytes = [0u8; HEADER_SIZE];
        bytes[..8].copy_from_slice(&FILE_MAGIC);
        put_u16(&mut bytes, 8, FORMAT_VERSION);
        bytes[10] = self.compression_level;
        put_u64(&mut bytes, 16, self.block_size_limit);
        put_u64(&mut bytes, 24, self.tokenizer_offset);
        put_u64(&mut bytes, 32, self.directory_offset);
        put_u64(&mut bytes, 40, self.row_count);
        put_u64(&mut bytes, 48, self.block_count);
        put_u64(&mut bytes, 56, self.file_size);
        let checksum = crc32fast::hash(&bytes[..CHECKSUM_OFFSET]);
        put_u32(&mut bytes, CHECKSUM_OFFSET, checksum);
        bytes
    }

    pub(crate) fn from_finished_file(file_bytes: &[u8]) -> Result<Self> {
        let header = Self::from_bytes(file_bytes)?;
        if header.file_size > file_bytes.len() as u64 {
            return Err(Error::Incomplete);
        }
        Ok(header)
    }

    pub(crate) fn from_bytes(file_bytes: &[u8]) -> Result<Self> {
        check_magic(file_bytes)?;
        let bytes = file_bytes.get(..HEADER_SIZE).ok_or(Error::Incomplete)?;
        if crc32fast::hash(&bytes[..CHECKSUM_OFFSET]) != get_u32(bytes, CHECKSUM_OFFSET) {
            return Err(Error::Incomplete);
        }
        let version = get_u16(bytes, 8);
        if version != FORMAT_VERSION {
            return Err(Error::UnsupportedVersion(version));
        }
        Ok(Self {
            compression_level: bytes[10],
            block_size_limit: get_u64(bytes, 16),
            tokenizer_offset: get_u64(bytes, 24),
            directory_offset: get_u64(bytes, 32),
            row_count: get_u64(bytes, 40),
            block_count: get_u64(bytes, 48),
            file_size: get_u64(bytes, 56),
        })
    }
}

pub(crate) fn check_magic(file_bytes: &[u8]) -> Result<()> {
    match file_bytes.get(..FILE_MAGIC.len()) {
        Some(magic) if magic == FILE_MAGIC => Ok(()),
        _ => Err(Error::NotATokenFile),
    }
}
