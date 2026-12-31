import atexit
import fcntl
import functools
import pathlib
import shutil
import subprocess
import tempfile

import numpy

import tokn

PROJECT_FOLDER = pathlib.Path(__file__).resolve().parents[2]
ROW_COUNT = 3000
BATCH_ROW_COUNT = 32
SMALL_MEMORY_BUDGET = 96 * 1024
END_TOKEN = "<end>"


def get_input_text(row_index):
    question = "what comes after this? " * (row_index % 7)
    return f"question {row_index}: {question}"


def get_output_text(row_index):
    return "answer é " * (row_index % 4) + str(row_index)


def get_metadata(row_index):
    return f"source {row_index}"


@functools.cache
def get_test_file():
    folder = tempfile.mkdtemp(prefix="tokn_python_test_")
    atexit.register(shutil.rmtree, folder, ignore_errors=True)
    path = pathlib.Path(folder) / "rows.tokn"
    command = ["cargo", "run", "--release", "--quiet", "--example", "write_test_file"]
    subprocess.run(command + ["--", str(path), str(ROW_COUNT)], cwd=PROJECT_FOLDER, check=True)
    return path


def expect_error(error_type, action):
    try:
        action()
    except error_type as error:
        assert str(error)
        return
    raise AssertionError(f"{error_type.__name__} was not raised")


def open_training_reader(shuffle_seed):
    return tokn.read_training(
        get_test_file(),
        memory_budget=SMALL_MEMORY_BUDGET,
        thread_count=4,
        shuffle_seed=shuffle_seed,
    )


def find_row_index(tokenizer, input_tokens):
    input_text = tokenizer.decode(input_tokens)
    return int(input_text.removeprefix("question ").split(":")[0])


def read_epoch_row_order(training_reader, tokenizer):
    row_order = []
    for batch in training_reader.batches(BATCH_ROW_COUNT):
        assert training_reader.memory_in_use <= SMALL_MEMORY_BUDGET
        for row_in_batch in range(len(batch)):
            row_index = find_row_index(tokenizer, batch.get_input(row_in_batch))
            output_text = tokenizer.decode(batch.get_output(row_in_batch))
            assert output_text == get_output_text(row_index)
            row_order.append(row_index)
    return row_order


def test_counts_match_the_written_file():
    reader = tokn.parse_tokn(get_test_file())
    assert reader.row_count == ROW_COUNT
    assert reader.block_count > 10


def test_rows_equal_what_was_written():
    reader = tokn.parse_tokn(get_test_file())
    tokenizer = reader.get_tokenizer()
    for row_index in range(ROW_COUNT):
        input_tokens, output_tokens = reader.read_row(row_index)
        assert input_tokens.dtype == numpy.uint16
        assert output_tokens.dtype == numpy.uint16
        assert tokenizer.decode(input_tokens) == get_input_text(row_index)
        assert tokenizer.decode(output_tokens) == get_output_text(row_index)
        assert reader.get_input_length(row_index) == len(input_tokens)
        assert reader.get_output_length(row_index) == len(output_tokens)
        assert reader.read_metadata(row_index) == get_metadata(row_index)


def test_blocks_hold_every_row_in_order():
    reader = tokn.parse_tokn(get_test_file())
    row_index = 0
    for block_index in range(reader.block_count):
        block = reader.read_block(block_index)
        for row_in_block in range(block.row_count):
            input_tokens, output_tokens = reader.read_row(row_index)
            assert numpy.array_equal(block.get_input(row_in_block), input_tokens)
            assert numpy.array_equal(block.get_output(row_in_block), output_tokens)
            row_index += 1
    assert row_index == ROW_COUNT


def test_batch_gives_flat_arrays_and_row_views():
    training_reader = open_training_reader(shuffle_seed=None)
    batch = training_reader.next_batch(BATCH_ROW_COUNT)
    assert batch.row_count == BATCH_ROW_COUNT
    assert batch.tokens.dtype == numpy.uint16
    assert batch.bounds.dtype == numpy.int64
    assert len(batch.bounds) == 2 * BATCH_ROW_COUNT + 1
    assert batch.bounds[-1] == len(batch.tokens) == batch.token_count
    assert batch.tokens.flags.writeable
    for row_in_batch in range(BATCH_ROW_COUNT):
        start, middle, end = batch.bounds[2 * row_in_batch : 2 * row_in_batch + 3]
        assert numpy.shares_memory(batch.get_input(row_in_batch), batch.tokens)
        assert numpy.array_equal(batch.get_input(row_in_batch), batch.tokens[start:middle])
        assert numpy.array_equal(batch.get_output(row_in_batch), batch.tokens[middle:end])
    expect_error(IndexError, lambda: batch.get_input(BATCH_ROW_COUNT))


def test_every_row_comes_once_per_epoch():
    for shuffle_seed in [None, 7]:
        training_reader = open_training_reader(shuffle_seed)
        tokenizer = training_reader.get_tokenizer()
        for epoch in range(2):
            assert training_reader.epoch == epoch
            row_order = read_epoch_row_order(training_reader, tokenizer)
            assert sorted(row_order) == list(range(ROW_COUNT))
            assert training_reader.next_batch(BATCH_ROW_COUNT) is None
            training_reader.start_next_epoch()


def test_same_seed_gives_the_same_order():
    tokenizer = tokn.parse_tokn(get_test_file()).get_tokenizer()
    first_order = read_epoch_row_order(open_training_reader(7), tokenizer)
    second_order = read_epoch_row_order(open_training_reader(7), tokenizer)
    other_order = read_epoch_row_order(open_training_reader(8), tokenizer)
    assert first_order == second_order
    assert first_order != other_order
    assert first_order != list(range(ROW_COUNT))


def test_memory_stays_under_the_budget():
    training_reader = open_training_reader(shuffle_seed=7)
    assert training_reader.memory_budget == SMALL_MEMORY_BUDGET
    assert training_reader.memory_in_use == 0
    row_count = 0
    while (batch := training_reader.next_batch(BATCH_ROW_COUNT)) is not None:
        assert training_reader.memory_in_use <= SMALL_MEMORY_BUDGET
        row_count += len(batch)
    assert row_count == ROW_COUNT
    assert 0 < training_reader.peak_memory_in_use <= SMALL_MEMORY_BUDGET


def test_defaults_never_change():
    assert tokn.DEFAULT_MEMORY_BUDGET == 1024**3
    assert tokn.DEFAULT_CACHED_BLOCK_COUNT == 8
    assert tokn.parse_tokn(get_test_file(), cached_block_count=1).row_count == ROW_COUNT
    expect_error(ValueError, lambda: tokn.parse_tokn(get_test_file(), cached_block_count=0))
    assert tokn.read_training(get_test_file()).memory_budget == 1024**3


def test_a_batch_of_zero_rows_is_refused():
    training_reader = open_training_reader(shuffle_seed=None)
    expect_error(ValueError, lambda: training_reader.next_batch(0))
    expect_error(ValueError, lambda: training_reader.batches(0))
    assert len(training_reader.next_batch(BATCH_ROW_COUNT)) == BATCH_ROW_COUNT


def test_a_huge_cached_block_count_is_accepted():
    reader = tokn.parse_tokn(get_test_file(), cached_block_count=2**62)
    assert len(reader.read_row(ROW_COUNT - 1)[0]) > 0


def test_tokenizer_gives_back_the_text():
    tokenizer = tokn.parse_tokn(get_test_file()).get_tokenizer()
    text = f"question 12: what comes after this? naïve 日本語 {END_TOKEN}\n"
    assert tokenizer.token_count > 256
    assert tokenizer.decode(tokenizer.encode(text)) == text
    assert tokenizer.decode(tokenizer.encode_plain(text)) == text
    assert tokenizer.decode(tokenizer.encode(text).tolist()) == text
    assert len(tokenizer.encode(END_TOKEN)) == 1
    assert len(tokenizer.encode_plain(END_TOKEN)) > 1
    assert tokenizer.encode(text).dtype == numpy.uint16


def test_missing_file_raises():
    missing_path = get_test_file().with_name("missing.tokn")
    expect_error(FileNotFoundError, lambda: tokn.parse_tokn(missing_path))
    expect_error(FileNotFoundError, lambda: tokn.read_training(missing_path))


def test_a_file_in_use_raises_an_os_error():
    path = get_test_file().with_name("in_use.tokn")
    shutil.copy(get_test_file(), path)
    with open(path, "rb+") as locked_file:
        fcntl.flock(locked_file, fcntl.LOCK_EX)
        expect_error(OSError, lambda: tokn.parse_tokn(path))
        expect_error(OSError, lambda: tokn.read_training(path))
    assert tokn.parse_tokn(path).row_count == ROW_COUNT


def test_wrong_file_and_wrong_row_raise():
    wrong_path = get_test_file().with_name("wrong.tokn")
    wrong_path.write_bytes(b"this is not a tokn file" * 20)
    reader = tokn.parse_tokn(get_test_file())
    expect_error(ValueError, lambda: tokn.parse_tokn(wrong_path))
    expect_error(IndexError, lambda: reader.read_row(ROW_COUNT))
    expect_error(IndexError, lambda: reader.read_block(reader.block_count))
    expect_error(ValueError, lambda: reader.get_tokenizer().decode([65535]))


def run_all_tests():
    tests = {name: test for name, test in globals().items() if name.startswith("test_")}
    for name, test in tests.items():
        test()
        print(f"passed {name}")
    print(f"{len(tests)} tests passed")


if __name__ == "__main__":
    run_all_tests()
