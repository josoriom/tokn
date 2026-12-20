use crate::error::{Error, Result};

pub const DEFAULT_BLOCK_SIZE_LIMIT: u64 = 1024 * 1024;
pub const DEFAULT_COMPRESSION_LEVEL: u8 = 22;
pub const DEFAULT_CACHED_BLOCK_COUNT: usize = 8;

const ALLOWED_COMPRESSION_LEVELS: [u8; 4] = [1, 9, 12, 22];

#[derive(Clone, Debug, PartialEq)]
pub struct WriteToknOptions {
    pub block_size_limit: u64,
    pub compression_level: u8,
}

impl Default for WriteToknOptions {
    fn default() -> Self {
        Self {
            block_size_limit: DEFAULT_BLOCK_SIZE_LIMIT,
            compression_level: DEFAULT_COMPRESSION_LEVEL,
        }
    }
}

impl WriteToknOptions {
    pub(crate) fn check(&self) -> Result<()> {
        if self.block_size_limit == 0 {
            return Err(Error::invalid_option("block_size_limit must be 1 or more"));
        }
        self.check_compression_level()
    }

    pub(crate) fn check_compression_level(&self) -> Result<()> {
        if !ALLOWED_COMPRESSION_LEVELS.contains(&self.compression_level) {
            return Err(Error::invalid_option(
                "compression_level must be 1, 9, 12 or 22",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ParseToknOptions {
    pub cached_block_count: usize,
}

impl Default for ParseToknOptions {
    fn default() -> Self {
        Self {
            cached_block_count: DEFAULT_CACHED_BLOCK_COUNT,
        }
    }
}

impl ParseToknOptions {
    pub(crate) fn check(&self) -> Result<()> {
        if self.cached_block_count == 0 {
            return Err(Error::invalid_option(
                "cached_block_count must be 1 or more",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct AppendToknOptions {}

impl AppendToknOptions {
    pub(crate) fn check(&self) -> Result<()> {
        Ok(())
    }
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct RepairToknOptions {}

impl RepairToknOptions {
    pub(crate) fn check(&self) -> Result<()> {
        Ok(())
    }
}
