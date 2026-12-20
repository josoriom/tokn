use crate::block::Block;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct TrainingRow<'reader> {
    pub input: &'reader [u16],
    pub output: &'reader [u16],
}

#[derive(Clone, Copy)]
pub(crate) struct RowSlot {
    block_slot: u32,
    row_in_block: u32,
}

struct WindowBlock {
    block: Block,
    rows_left: usize,
    memory_size: usize,
}

#[derive(Default)]
pub(crate) struct Window {
    blocks: Vec<Option<WindowBlock>>,
    free_block_slots: Vec<u32>,
    row_slots: Vec<RowSlot>,
    block_count: usize,
    memory_in_use: usize,
    finished_block_slot: Option<u32>,
}

impl Window {
    pub(crate) fn row_count(&self) -> usize {
        self.row_slots.len()
    }

    pub(crate) fn has_room_for(&self, memory_size: usize, memory_budget: usize) -> bool {
        self.block_count == 0 || self.memory_in_use + memory_size <= memory_budget
    }

    pub(crate) fn add_block(&mut self, block: Block, memory_size: usize) {
        let row_count = block.row_count();
        let block_slot = self.find_free_block_slot();
        self.row_slots
            .extend((0..row_count as u32).rev().map(|row_in_block| RowSlot {
                block_slot,
                row_in_block,
            }));
        self.blocks[block_slot as usize] = Some(WindowBlock {
            block,
            rows_left: row_count,
            memory_size,
        });
        self.block_count += 1;
        self.memory_in_use += memory_size;
    }

    pub(crate) fn take_row(&mut self, position: usize) -> RowSlot {
        let row_slot = self.row_slots.swap_remove(position);
        if let Some(window_block) = &mut self.blocks[row_slot.block_slot as usize] {
            window_block.rows_left -= 1;
            if window_block.rows_left == 0 {
                self.finished_block_slot = Some(row_slot.block_slot);
            }
        }
        row_slot
    }

    pub(crate) fn get_row(&self, row_slot: RowSlot) -> Option<TrainingRow<'_>> {
        let window_block = self.blocks[row_slot.block_slot as usize].as_ref()?;
        let row_in_block = row_slot.row_in_block as usize;
        Some(TrainingRow {
            input: window_block.block.get_input(row_in_block),
            output: window_block.block.get_output(row_in_block),
        })
    }

    pub(crate) fn release_finished_block(&mut self) -> usize {
        let Some(block_slot) = self.finished_block_slot.take() else {
            return 0;
        };
        let Some(window_block) = self.blocks[block_slot as usize].take() else {
            return 0;
        };
        self.free_block_slots.push(block_slot);
        self.block_count -= 1;
        self.memory_in_use -= window_block.memory_size;
        window_block.memory_size
    }

    pub(crate) fn clear(&mut self) -> usize {
        let released_memory = self.memory_in_use;
        *self = Self::default();
        released_memory
    }

    fn find_free_block_slot(&mut self) -> u32 {
        self.free_block_slots.pop().unwrap_or_else(|| {
            self.blocks.push(None);
            (self.blocks.len() - 1) as u32
        })
    }
}
