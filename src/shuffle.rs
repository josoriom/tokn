pub(crate) fn shuffle_u32(values: &[u32], output: &mut [u8]) {
    let count = values.len();
    for (index, value) in values.iter().enumerate() {
        for (plane, byte) in value.to_le_bytes().into_iter().enumerate() {
            output[plane * count + index] = byte;
        }
    }
}

pub(crate) fn unshuffle_u32(input: &[u8], values: &mut Vec<u32>) {
    let count = input.len() / 4;
    values.extend((0..count).map(|index| {
        u32::from_le_bytes([
            input[index],
            input[count + index],
            input[2 * count + index],
            input[3 * count + index],
        ])
    }));
}
