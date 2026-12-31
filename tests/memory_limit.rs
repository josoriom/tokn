use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::path::{Path, PathBuf};

use tokn::{
    Error, ParseToknOptions, RepairToknOptions, Tokenizer, WriteToknOptions, parse_tokn,
    repair_tokn, write_tokn,
};

const FILE_HEADER_SIZE: usize = 128;
const DIRECTORY_OFFSET_FIELD: usize = 32;
const FRAME_HEADER_SIZE: usize = 48;
const FRAME_STORED_SIZE_FIELD: usize = 8;
const FRAME_RAW_SIZE_FIELD: usize = 16;
const FRAME_PAYLOAD_CHECKSUM_FIELD: usize = 40;
const FRAME_CHECKSUM_FIELD: usize = 44;
const BLOCK_ENTRY_SIZE: usize = 32;
const LENGTHS_SIZE_PER_ROW: u64 = 8;
const TOKEN_SIZE: u64 = 2;
const ROW_LENGTH: u64 = 4000;
const MEMORY_LIMIT: usize = 16 * 1024 * 1024;
const CLAIMED_SIZE: u64 = 2 * MEMORY_LIMIT as u64;

thread_local! {
    static ALLOCATION_LIMIT: Cell<usize> = const { Cell::new(usize::MAX) };
}

struct LimitedAllocator;

unsafe impl GlobalAlloc for LimitedAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if layout.size() > ALLOCATION_LIMIT.get() {
            return std::ptr::null_mut();
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        if layout.size() > ALLOCATION_LIMIT.get() {
            return std::ptr::null_mut();
        }
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        unsafe { System.dealloc(pointer, layout) }
    }
}

#[global_allocator]
static ALLOCATOR: LimitedAllocator = LimitedAllocator;

fn run_with_limited_memory<Output>(action: impl FnOnce() -> Output) -> Output {
    ALLOCATION_LIMIT.set(MEMORY_LIMIT);
    let output = action();
    ALLOCATION_LIMIT.set(usize::MAX);
    output
}

struct TestFile {
    path: PathBuf,
}

impl TestFile {
    fn new(name: &str) -> Self {
        let file_name = format!("tokn_{}_memory_{}.tokn", std::process::id(), name);
        Self {
            path: std::env::temp_dir().join(file_name),
        }
    }
}

impl Drop for TestFile {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

fn get_u64(bytes: &[u8], offset: usize) -> u64 {
    u64::from_le_bytes(bytes[offset..offset + 8].try_into().unwrap())
}

fn put_u32(bytes: &mut [u8], offset: usize, value: u32) {
    bytes[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

fn put_u64(bytes: &mut [u8], offset: usize, value: u64) {
    bytes[offset..offset + 8].copy_from_slice(&value.to_le_bytes());
}

fn seal_frame(bytes: &mut [u8], frame_start: usize) {
    let stored_size = get_u64(bytes, frame_start + FRAME_STORED_SIZE_FIELD) as usize;
    let payload_start = frame_start + FRAME_HEADER_SIZE;
    let payload_checksum = crc32fast::hash(&bytes[payload_start..payload_start + stored_size]);
    put_u32(
        bytes,
        frame_start + FRAME_PAYLOAD_CHECKSUM_FIELD,
        payload_checksum,
    );
    let checksum_field = frame_start + FRAME_CHECKSUM_FIELD;
    let checksum = crc32fast::hash(&bytes[frame_start..checksum_field]);
    put_u32(bytes, checksum_field, checksum);
}

fn write_one_row_file(path: &Path) {
    let tokenizer = Tokenizer::new().to_bytes();
    let mut writer = write_tokn(path, &tokenizer, WriteToknOptions::default()).unwrap();
    let input: Vec<u16> = (0..ROW_LENGTH)
        .map(|position| (position * position / 7 % 251) as u16)
        .collect();
    writer.add_row(&input, &[], None).unwrap();
    writer.finish().unwrap();
}

fn write_file_that_claims_too_much_memory(path: &Path) {
    write_one_row_file(path);
    let mut bytes = std::fs::read(path).unwrap();
    let directory_start = get_u64(&bytes, DIRECTORY_OFFSET_FIELD) as usize;
    let block_table_start = directory_start + FRAME_HEADER_SIZE;
    let token_count = (CLAIMED_SIZE - LENGTHS_SIZE_PER_ROW) / TOKEN_SIZE;
    let row_table_start = block_table_start + BLOCK_ENTRY_SIZE;
    put_u32(&mut bytes, row_table_start, token_count as u32);
    seal_frame(&mut bytes, directory_start);
    let rows_start = get_u64(&bytes, block_table_start) as usize;
    put_u64(&mut bytes, rows_start + FRAME_RAW_SIZE_FIELD, CLAIMED_SIZE);
    seal_frame(&mut bytes, rows_start);
    std::fs::write(path, bytes).unwrap();
}

#[test]
fn a_block_that_does_not_fit_in_memory_gives_an_error() {
    let file = TestFile::new("read");
    write_file_that_claims_too_much_memory(&file.path);
    let reader = parse_tokn(&file.path, ParseToknOptions::default()).unwrap();
    let result = run_with_limited_memory(|| reader.read_block(0));
    assert!(
        matches!(&result, Err(Error::Io(error)) if error.kind() == std::io::ErrorKind::OutOfMemory)
    );
}

#[test]
fn a_repair_without_enough_memory_leaves_the_file_unchanged() {
    let file = TestFile::new("repair");
    write_file_that_claims_too_much_memory(&file.path);
    let mut bytes = std::fs::read(&file.path).unwrap();
    bytes[FILE_HEADER_SIZE - 1] ^= 1;
    std::fs::write(&file.path, &bytes).unwrap();
    let result = run_with_limited_memory(|| repair_tokn(&file.path, RepairToknOptions::default()));
    assert!(matches!(result, Err(Error::Io(_))));
    assert_eq!(std::fs::read(&file.path).unwrap(), bytes);
}
