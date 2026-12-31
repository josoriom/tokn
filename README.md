# tokn

A binary file format for AI training data. A file holds rows of token ids
(`input` and `output`) in small compressed blocks, with the tokenizer inside.
The library is written in Rust. The Python module only wraps it, so there is
one implementation of the format. The format is described in `spec/v1.md`.

## The API in one look

Every action is one function: the main input first, the options last.

| Action | Rust | Python |
|---|---|---|
| Create a file | `write_tokn(path, tokenizer, WriteToknOptions)` | |
| Open a file | `parse_tokn(path, ParseToknOptions)` | `tokn.parse_tokn(path)` |
| Add rows to a file | `append_tokn(path, AppendToknOptions)` | |
| Read for training | `read_training(path, ReadTrainingOptions)` | `tokn.read_training(path)` |
| Repair a cut file | `repair_tokn(path, RepairToknOptions)` | |

Readers share a file; a writer, appender or repair needs it alone, so opening a file that is in use returns `Error::FileInUse`.
A file system without locks, such as some network drives, cannot do this check: files there open without it.

The public API is frozen: new features only add functions or option fields.
Always build options with `..Default::default()`, so a new field never breaks your code:

```rust
let options = WriteToknOptions {
    compression_level: 12,
    ..Default::default()
};
```

## Rust

```toml
[dependencies]
tokn = { git = "https://github.com/josoriom/tokn" }
```

Everything is imported from the crate root: `use tokn::{write_tokn, WriteToknOptions};`.
Paths can be text or `Path`. The five file functions and their readers and writers return `tokn::Result`,
with the error type `tokn::Error`. `Tokenizer` methods return `TokenizerError`; `?` turns it into `tokn::Error`.

### Tokenizer

```rust
let mut tokenizer = Tokenizer::new();
let options = TrainTokenizerOptions {
    token_count: 8192,
    ..Default::default()
};
tokenizer.train(&["fn main() {}", "let x = 1;"], options)?;
tokenizer.add_special_token("<|end|>")?;
let token_ids = tokenizer.encode_plain("fn main() {}");
let text = tokenizer.decode(&token_ids)?;
```

| Option | Default | Meaning |
|---|---|---|
| `token_count` | 8,192 | training stops at this many tokens; at most `MAX_TOKEN_COUNT` (65,536) |

| Call | Result |
|---|---|
| `encode(text)` | token ids; special token names in the text become special tokens |
| `encode_plain(text)` | token ids; all the text stays text. Use it for raw data |
| `decode(token_ids)`, `decode_bytes(token_ids)` | the text, or its bytes |
| `add_token(bytes)`, `add_special_token(name)` | the id of the token, new or old |
| `find_token_id(bytes)`, `get_token(id)`, `is_special(id)`, `token_count()` | look up tokens |
| `to_bytes()`, `Tokenizer::from_bytes(bytes)` | the bytes stored in a file, and back |
| `extends(&older)` | true when every old id keeps its meaning |

### write_tokn

```rust
let mut writer = write_tokn("data.tokn", &tokenizer.to_bytes(), WriteToknOptions::default())?;
writer.add_row(&input_tokens, &output_tokens, Some("commit 1a2b"))?;
writer.finish()?;
```

| Option | Default | Meaning |
|---|---|---|
| `block_size_limit` | 1,048,576 | bytes of rows before a block is closed; rows are never split |
| `compression_level` | 22 | zstd level: 1, 9, 12 or 22 |

The metadata of a row is optional text. A writer that is dropped without `finish` leaves a file that needs `repair_tokn`.

### parse_tokn

```rust
let reader = parse_tokn("data.tokn", ParseToknOptions::default())?;
let row = reader.read_row(0)?;
let tokenizer = Tokenizer::from_bytes(reader.get_tokenizer())?;
println!("{} {}", reader.row_count(), tokenizer.decode(&row.input)?);
```

| Option | Default | Meaning |
|---|---|---|
| `cached_block_count` | 8 | decompressed blocks kept in memory for `read_row`, and the same count for `read_metadata` |

Opening a file decompresses nothing. A block is decompressed when a row in it is asked for.

| Call | Result |
|---|---|
| `row_count()`, `block_count()`, `block_size_limit()` | facts read from the header |
| `get_tokenizer()` | the tokenizer bytes |
| `read_row(row_index)` | a `Row` with `input` and `output` |
| `find_block(row_index)`, `read_block(block_index)` | the block of a row, and all rows of one `Block` |
| `read_metadata(row_index)` | the metadata of the row, or `None` |
| `get_input_length(row_index)`, `get_output_length(row_index)` | token counts, read from the directory |

A `Block` gives `first_row()`, `row_count()`, `token_count()`, `get_input(row_in_block)`,
`get_output(row_in_block)`, `get_row(row_in_block)` and `into_tokens_and_bounds()`.

### append_tokn

```rust
let mut appender = append_tokn("data.tokn", AppendToknOptions::default())?;
appender.set_tokenizer(&bigger_tokenizer.to_bytes())?;
appender.add_row(&input_tokens, &output_tokens, None)?;
appender.finish()?;
```

`AppendToknOptions` has no fields yet. `set_tokenizer` is only needed for new tokens;
a tokenizer that changes or drops an old token is refused.

### read_training

```rust
let options = ReadTrainingOptions {
    shuffle_seed: Some(7),
    ..Default::default()
};
let mut training_reader = read_training("data.tokn", options)?;
while let Some(batch) = training_reader.next_batch(32)? {
    let first_input = batch.get_input(0);
}
training_reader.start_next_epoch()?;
```

| Option | Default | Meaning |
|---|---|---|
| `memory_budget` | 1,073,741,824 (1 GiB) | most bytes that decompressed blocks may use |
| `thread_count` | one per CPU core | threads that decompress blocks ahead |
| `shuffle_seed` | `None` | `None` reads in file order; the same seed gives the same order |

| Call | Result |
|---|---|
| `next_batch(row_count)` | a `Batch`, or `None` at the end of the epoch; `row_count` must be 1 or more |
| `fill_batch(&mut batch, row_count)` | the same, into a batch that is used again |
| `next_row()` | one `TrainingRow` with `input` and `output`, or `None` |
| `start_next_epoch()` | starts the next pass over the file |
| `row_count()`, `block_count()`, `epoch()`, `get_tokenizer()` | facts about the file and the pass |
| `memory_budget()`, `memory_in_use()`, `peak_memory_in_use()` | memory, in bytes |

A `Batch` gives `row_count()`, `token_count()`, `is_empty()`, `tokens()`, `bounds()`,
`get_input(row_in_batch)`, `get_output(row_in_batch)` and `into_tokens_and_bounds()`.

### repair_tokn

```rust
repair_tokn("data.tokn", RepairToknOptions::default())?;
```

Rebuilds the directory of a file that was cut while it was written. A complete file is left unchanged. `RepairToknOptions` has no fields yet.

## Python

Python parser for tokn files. Options are keyword arguments with the same names and defaults as in Rust.

### Install

Rust and Python 3.9 or newer must be installed. The install builds the Rust code.

```
pip install git+https://github.com/josoriom/tokn
```

To work on the code, in a virtual environment:

```
pip install maturin numpy
maturin develop --release
python tests/python/test_tokn.py
```

### parse_tokn

```python
import tokn

reader = tokn.parse_tokn("data.tokn", cached_block_count=8)
tokenizer = reader.get_tokenizer()
input_tokens, output_tokens = reader.read_row(0)
print(reader.row_count, tokenizer.decode(input_tokens))
```

Token ids come as numpy `uint16` arrays.

### read_training, with PyTorch

```python
import numpy
import tokn
import torch

reader = tokn.read_training("data.tokn", memory_budget=1024**3, shuffle_seed=7)
for epoch in range(3):
    for batch in reader.batches(32):
        tokens = torch.from_numpy(batch.tokens.astype(numpy.int64)).to("cuda")
        bounds = torch.from_numpy(batch.bounds)
        first_input = tokens[bounds[0] : bounds[1]]
        first_output = tokens[bounds[1] : bounds[2]]
    reader.start_next_epoch()
```

- `batch.tokens` holds all rows of the batch, one after the other. `batch.bounds` says where
  each part starts: row `i` has its input at `bounds[2 * i]` to `bounds[2 * i + 1]` and its
  output at `bounds[2 * i + 1]` to `bounds[2 * i + 2]`.
- `batch.get_input(i)` and `batch.get_output(i)` give the same parts as numpy views, with no copy.
- `memory_budget`, `thread_count` and `shuffle_seed` mean the same as in Rust.
  `reader.memory_in_use` and `reader.peak_memory_in_use` show what is used.

### Other calls

| Call | Result |
|---|---|
| `reader.read_block(block_index)` | all rows of one block, as a batch |
| `reader.read_metadata(row_index)` | the metadata string of the row, or `None` |
| `reader.get_input_length(row_index)`, `reader.get_output_length(row_index)` | token counts, read from the directory |
| `tokenizer.encode(text)` | token ids; special token names in the text become special tokens |
| `tokenizer.encode_plain(text)` | token ids; all the text stays text |
| `tokenizer.decode(token_ids)` | the text |

Errors from Rust come as Python exceptions with the same message: `FileNotFoundError`,
`OSError` (also when the file is in use), `IndexError` for a row or block that does not exist, and `ValueError` for the rest.
