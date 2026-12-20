use super::TokenizerError;

pub(super) struct ByteReader<'bytes> {
    input: &'bytes [u8],
    position: usize,
}

impl<'bytes> ByteReader<'bytes> {
    pub(super) fn new(input: &'bytes [u8]) -> Self {
        Self { input, position: 0 }
    }

    pub(super) fn read_bytes(&mut self, length: usize) -> Result<&'bytes [u8], TokenizerError> {
        let end = self.position + length;
        let bytes = self
            .input
            .get(self.position..end)
            .ok_or_else(|| TokenizerError::invalid_bytes("the bytes end too early"))?;
        self.position = end;
        Ok(bytes)
    }

    pub(super) fn read_u8(&mut self) -> Result<u8, TokenizerError> {
        Ok(self.read_bytes(1)?[0])
    }

    pub(super) fn read_u16(&mut self) -> Result<u16, TokenizerError> {
        let bytes = self.read_bytes(2)?;
        Ok(u16::from_le_bytes([bytes[0], bytes[1]]))
    }

    pub(super) fn read_u32(&mut self) -> Result<u32, TokenizerError> {
        let bytes = self.read_bytes(4)?;
        Ok(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
    }

    pub(super) fn check_end(&self) -> Result<(), TokenizerError> {
        if self.position == self.input.len() {
            Ok(())
        } else {
            Err(TokenizerError::invalid_bytes(
                "there are extra bytes after the merge rules",
            ))
        }
    }
}
