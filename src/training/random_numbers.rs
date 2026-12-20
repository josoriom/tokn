const SEED_STEP: u64 = 0x9E37_79B9_7F4A_7C15;
const FIRST_MIX: u64 = 0xBF58_476D_1CE4_E5B9;
const SECOND_MIX: u64 = 0x94D0_49BB_1331_11EB;

pub(crate) struct RandomNumbers {
    state: u64,
}

impl RandomNumbers {
    pub(crate) fn new(seed: u64, epoch: u64) -> Self {
        let mut seed_numbers = Self { state: seed };
        let mixed_seed = seed_numbers.next();
        Self {
            state: mixed_seed ^ epoch.wrapping_mul(SEED_STEP),
        }
    }

    pub(crate) fn next(&mut self) -> u64 {
        self.state = self.state.wrapping_add(SEED_STEP);
        let mut value = self.state;
        value = (value ^ (value >> 30)).wrapping_mul(FIRST_MIX);
        value = (value ^ (value >> 27)).wrapping_mul(SECOND_MIX);
        value ^ (value >> 31)
    }

    pub(crate) fn next_below(&mut self, limit: usize) -> usize {
        ((u128::from(self.next()) * limit as u128) >> 64) as usize
    }

    pub(crate) fn shuffle(&mut self, values: &mut [usize]) {
        for last in (1..values.len()).rev() {
            values.swap(last, self.next_below(last + 1));
        }
    }
}
