#![allow(clippy::needless_update)]

use std::env::args;
use std::error::Error;

use tokn::{Tokenizer, TrainTokenizerOptions, WriteToknOptions, write_tokn};

const BLOCK_SIZE_LIMIT: u64 = 4096;
const WANTED_TOKEN_COUNT: usize = 400;
const END_TOKEN: &str = "<end>";

fn get_input_text(row_index: usize) -> String {
    let question = "what comes after this? ".repeat(row_index % 7);
    format!("question {row_index}: {question}")
}

fn get_output_text(row_index: usize) -> String {
    "answer é ".repeat(row_index % 4) + &row_index.to_string()
}

fn get_metadata(row_index: usize) -> String {
    format!("source {row_index}")
}

fn train_tokenizer(row_count: usize) -> Result<Tokenizer, Box<dyn Error>> {
    let texts: Vec<String> = (0..row_count)
        .flat_map(|row_index| [get_input_text(row_index), get_output_text(row_index)])
        .collect();
    let mut tokenizer = Tokenizer::new();
    tokenizer.train(
        &texts,
        TrainTokenizerOptions {
            token_count: WANTED_TOKEN_COUNT,
            ..Default::default()
        },
    )?;
    tokenizer.add_special_token(END_TOKEN)?;
    Ok(tokenizer)
}

fn write_test_file(path: &str, row_count: usize) -> Result<(), Box<dyn Error>> {
    let tokenizer = train_tokenizer(row_count)?;
    let options = WriteToknOptions {
        block_size_limit: BLOCK_SIZE_LIMIT,
        ..WriteToknOptions::default()
    };
    let mut writer = write_tokn(path, &tokenizer.to_bytes(), options)?;
    for row_index in 0..row_count {
        let input = tokenizer.encode_plain(&get_input_text(row_index));
        let output = tokenizer.encode_plain(&get_output_text(row_index));
        writer.add_row(&input, &output, Some(&get_metadata(row_index)))?;
    }
    writer.finish()?;
    Ok(())
}

fn main() -> Result<(), Box<dyn Error>> {
    let mut arguments = args().skip(1);
    let path = arguments.next().ok_or("give the output path")?;
    let row_count = arguments.next().ok_or("give the row count")?.parse()?;
    write_test_file(&path, row_count)
}
