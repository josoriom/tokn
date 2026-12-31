use std::fs::{File, TryLockError};

use crate::error::{Error, Result};

pub(crate) fn lock_shared(file: &File) -> Result<()> {
    check_lock(file.try_lock_shared())
}

pub(crate) fn lock_exclusive(file: &File) -> Result<()> {
    check_lock(file.try_lock())
}

fn check_lock(lock: std::result::Result<(), TryLockError>) -> Result<()> {
    match lock {
        Err(TryLockError::WouldBlock) => Err(Error::FileInUse),
        Ok(()) | Err(TryLockError::Error(_)) => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use std::io::{Error as IoError, ErrorKind};

    use super::*;

    #[test]
    fn a_file_system_without_locks_does_not_stop_the_open() {
        let unsupported = IoError::from(ErrorKind::Unsupported);
        let no_locks_available = IoError::other("no locks available");
        for error in [unsupported, no_locks_available] {
            assert!(check_lock(Err(TryLockError::Error(error))).is_ok());
        }
    }

    #[test]
    fn a_file_locked_by_another_is_in_use() {
        let lock = check_lock(Err(TryLockError::WouldBlock));
        assert!(matches!(lock, Err(Error::FileInUse)));
    }
}
