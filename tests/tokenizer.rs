#![allow(clippy::needless_update)]

use tokn::{MAX_TOKEN_COUNT, Tokenizer, TokenizerError, TrainTokenizerOptions};

const SAMPLE_CODE: &str = "fn add_numbers(left: u32, right: u32) -> u32 {\n    let total = left + right;\n    total\n}\n\nfn get_total(numbers: &[u32]) -> u32 {\n    let mut total = 0;\n    for number in numbers {\n        total = add_numbers(total, *number);\n    }\n    total\n}\n\nfn find_number(numbers: &[u32], wanted: u32) -> Option<usize> {\n    numbers.iter().position(|number| *number == wanted)\n}\n";

const NON_ASCII_TEXT: &str =
    "café señor naïve 日本語 🦀🚀\tcolumn\ttab\r\nsecond line\r\n\n   indent ±∞";

fn get_trained_tokenizer() -> Tokenizer {
    let mut tokenizer = Tokenizer::new();
    tokenizer.add_special_token("<|bos|>").unwrap();
    tokenizer.add_special_token("<|eos|>").unwrap();
    tokenizer
        .train(
            &[SAMPLE_CODE, NON_ASCII_TEXT],
            TrainTokenizerOptions {
                token_count: 400,
                ..Default::default()
            },
        )
        .unwrap();
    tokenizer
}

fn check_round_trip(tokenizer: &Tokenizer, text: &str) {
    assert_eq!(tokenizer.decode(&tokenizer.encode(text)).unwrap(), text);
    assert_eq!(
        tokenizer.decode(&tokenizer.encode_plain(text)).unwrap(),
        text
    );
}

#[test]
fn new_tokenizer_holds_the_256_bytes() {
    let tokenizer = Tokenizer::new();
    assert_eq!(tokenizer.token_count(), 256);
    for byte in 0..=u8::MAX {
        assert_eq!(tokenizer.get_token(u16::from(byte)), Some(&[byte][..]));
        assert_eq!(tokenizer.find_token_id(&[byte]), Some(u16::from(byte)));
    }
}

#[test]
fn ascii_text_makes_a_round_trip() {
    check_round_trip(&Tokenizer::new(), SAMPLE_CODE);
    check_round_trip(&get_trained_tokenizer(), SAMPLE_CODE);
    check_round_trip(
        &get_trained_tokenizer(),
        "text that was never seen: x9 == [1, 2]; #done",
    );
}

#[test]
fn non_ascii_text_makes_a_round_trip() {
    check_round_trip(&Tokenizer::new(), NON_ASCII_TEXT);
    check_round_trip(&get_trained_tokenizer(), NON_ASCII_TEXT);
    check_round_trip(
        &get_trained_tokenizer(),
        "\u{0}\u{7f}\u{80}\u{10ffff} ñandú\r\r\n\t \t",
    );
}

#[test]
fn empty_text_makes_a_round_trip() {
    let tokenizer = get_trained_tokenizer();
    assert!(tokenizer.encode("").is_empty());
    assert_eq!(tokenizer.decode(&[]).unwrap(), "");
}

#[test]
fn every_byte_can_be_decoded() {
    let tokenizer = get_trained_tokenizer();
    let ids: Vec<u16> = (0..=255).collect();
    let bytes: Vec<u8> = (0..=255).collect();
    assert_eq!(tokenizer.decode_bytes(&ids).unwrap(), bytes);
    assert_eq!(tokenizer.decode(&[0xff]), Err(TokenizerError::InvalidText));
}

#[test]
fn text_with_special_tokens_makes_a_round_trip() {
    let tokenizer = get_trained_tokenizer();
    let bos = tokenizer.find_token_id(b"<|bos|>").unwrap();
    let eos = tokenizer.find_token_id(b"<|eos|>").unwrap();
    let text = "<|bos|>fn main() {}<|eos|><|eos|> tail <|bo";
    let ids = tokenizer.encode(text);
    assert_eq!(ids[0], bos);
    assert_eq!(ids.iter().filter(|&&id| id == eos).count(), 2);
    assert_eq!(tokenizer.decode(&ids).unwrap(), text);
}

#[test]
fn plain_encoding_keeps_special_names_as_text() {
    let tokenizer = get_trained_tokenizer();
    let text = "<|bos|>fn main() {}<|eos|>";
    let ids = tokenizer.encode_plain(text);
    assert!(ids.iter().all(|&id| !tokenizer.is_special(id)));
    assert_eq!(tokenizer.decode(&ids).unwrap(), text);
}

#[test]
fn the_longest_special_token_wins() {
    let mut tokenizer = Tokenizer::new();
    let short = tokenizer.add_special_token("<|a|>").unwrap();
    let long = tokenizer.add_special_token("<|a|><|b|>").unwrap();
    assert_eq!(tokenizer.encode("<|a|><|b|><|a|>"), vec![long, short]);
}

#[test]
fn tokens_are_unique() {
    let mut tokenizer = Tokenizer::new();
    let first = tokenizer.add_token(b"hello").unwrap();
    let count = tokenizer.token_count();
    assert_eq!(tokenizer.add_token(b"hello").unwrap(), first);
    assert_eq!(tokenizer.add_token(b"a").unwrap(), u16::from(b'a'));
    assert_eq!(tokenizer.token_count(), count);

    let special = tokenizer.add_special_token("<|bos|>").unwrap();
    assert_eq!(tokenizer.add_special_token("<|bos|>").unwrap(), special);
    assert_eq!(tokenizer.add_token(b"<|bos|>").unwrap(), special);
    assert_eq!(tokenizer.token_count(), count + 1);
}

#[test]
fn new_tokens_go_at_the_end() {
    let mut tokenizer = Tokenizer::new();
    assert_eq!(tokenizer.add_token(b"first").unwrap(), 256);
    assert_eq!(tokenizer.add_special_token("<|second|>").unwrap(), 257);
    assert_eq!(tokenizer.add_token(b"third").unwrap(), 258);
}

#[test]
fn bad_tokens_are_refused() {
    let mut tokenizer = Tokenizer::new();
    assert_eq!(tokenizer.add_token(b""), Err(TokenizerError::EmptyToken));
    assert_eq!(
        tokenizer.add_special_token(""),
        Err(TokenizerError::EmptyToken)
    );
    assert_eq!(
        tokenizer.add_token(&vec![b'a'; 65_536]),
        Err(TokenizerError::TokenTooLong)
    );
    assert_eq!(
        tokenizer.add_special_token("a"),
        Err(TokenizerError::TokenIsNotSpecial)
    );
    assert_eq!(
        tokenizer.decode(&[9_999]),
        Err(TokenizerError::UnknownTokenId(9_999))
    );
}

#[test]
fn ids_never_change_after_more_tokens_are_added() {
    let mut tokenizer = get_trained_tokenizer();
    let old_tokens: Vec<Vec<u8>> = (0..tokenizer.token_count())
        .map(|id| tokenizer.get_token(id as u16).unwrap().to_vec())
        .collect();
    let old_ids = tokenizer.encode(SAMPLE_CODE);

    tokenizer.add_special_token("<|code|>").unwrap();
    tokenizer.add_token(b"a new token").unwrap();
    tokenizer
        .train(
            &["let other_text = other_text + other_text + other_text;"],
            TrainTokenizerOptions {
                token_count: 450,
                ..Default::default()
            },
        )
        .unwrap();

    assert!(tokenizer.token_count() > old_tokens.len());
    for (id, old_token) in old_tokens.iter().enumerate() {
        assert_eq!(tokenizer.get_token(id as u16), Some(&old_token[..]));
    }
    assert_eq!(tokenizer.decode(&old_ids).unwrap(), SAMPLE_CODE);
    check_round_trip(&tokenizer, SAMPLE_CODE);
}

#[test]
fn the_tokenizer_refuses_to_grow_past_the_limit() {
    let mut tokenizer = Tokenizer::new();
    for number in 0..(MAX_TOKEN_COUNT - 256) {
        tokenizer
            .add_token(format!("token {number}").as_bytes())
            .unwrap();
    }
    assert_eq!(tokenizer.token_count(), MAX_TOKEN_COUNT);
    assert_eq!(
        tokenizer.add_token(b"one too many"),
        Err(TokenizerError::TooManyTokens)
    );
    assert_eq!(
        tokenizer.add_special_token("<|one too many|>"),
        Err(TokenizerError::TooManyTokens)
    );
    assert_eq!(tokenizer.add_token(b"token 0").unwrap(), 256);
    assert_eq!(tokenizer.token_count(), MAX_TOKEN_COUNT);
    let too_many_tokens = TrainTokenizerOptions {
        token_count: MAX_TOKEN_COUNT + 1,
        ..Default::default()
    };
    assert!(matches!(
        tokenizer.train(&[SAMPLE_CODE], too_many_tokens),
        Err(TokenizerError::InvalidOption(_))
    ));
    assert_eq!(
        Tokenizer::from_bytes(&tokenizer.to_bytes()).unwrap(),
        tokenizer
    );
}

#[test]
fn bytes_make_a_round_trip() {
    let tokenizer = get_trained_tokenizer();
    let bytes = tokenizer.to_bytes();
    let loaded = Tokenizer::from_bytes(&bytes).unwrap();
    assert_eq!(loaded, tokenizer);
    assert_eq!(loaded.to_bytes(), bytes);
    assert_eq!(loaded.encode(SAMPLE_CODE), tokenizer.encode(SAMPLE_CODE));
    assert_eq!(
        loaded.encode(NON_ASCII_TEXT),
        tokenizer.encode(NON_ASCII_TEXT)
    );
    assert_eq!(
        Tokenizer::from_bytes(&Tokenizer::new().to_bytes()).unwrap(),
        Tokenizer::new()
    );
}

#[test]
fn the_byte_layout_is_fixed() {
    let mut tokenizer = Tokenizer::new();
    tokenizer.add_special_token("<|x|>").unwrap();
    tokenizer
        .train(
            &["abab abab"],
            TrainTokenizerOptions {
                token_count: 258,
                ..Default::default()
            },
        )
        .unwrap();
    let bytes = tokenizer.to_bytes();

    assert_eq!(&bytes[0..4], &258u32.to_le_bytes());
    assert_eq!(&bytes[4..8], &1u32.to_le_bytes());
    assert_eq!(&bytes[8..12], &[0, 1, 0, 0]);
    let special_start = 8 + 256 * 4;
    assert_eq!(
        &bytes[special_start..special_start + 8],
        &[1, 5, 0, b'<', b'|', b'x', b'|', b'>']
    );
    assert_eq!(
        &bytes[special_start + 8..special_start + 13],
        &[0, 2, 0, b'a', b'b']
    );
    assert_eq!(&bytes[special_start + 13..], &[b'a', 0, b'b', 0, 1, 1]);
}

#[test]
fn bad_bytes_are_refused() {
    let bytes = get_trained_tokenizer().to_bytes();
    assert!(matches!(
        Tokenizer::from_bytes(&[]),
        Err(TokenizerError::InvalidBytes(_))
    ));
    assert!(matches!(
        Tokenizer::from_bytes(&bytes[..bytes.len() - 1]),
        Err(TokenizerError::InvalidBytes(_))
    ));

    let mut extra_bytes = bytes.clone();
    extra_bytes.push(0);
    assert!(matches!(
        Tokenizer::from_bytes(&extra_bytes),
        Err(TokenizerError::InvalidBytes(_))
    ));

    let mut wrong_first_token = bytes.clone();
    wrong_first_token[11] = 7;
    assert!(matches!(
        Tokenizer::from_bytes(&wrong_first_token),
        Err(TokenizerError::InvalidBytes(_))
    ));

    let mut wrong_rule = bytes.clone();
    let last = wrong_rule.len() - 1;
    wrong_rule[last] = 0xff;
    assert!(matches!(
        Tokenizer::from_bytes(&wrong_rule),
        Err(TokenizerError::InvalidBytes(_))
    ));
}

#[test]
fn training_is_deterministic() {
    let first = get_trained_tokenizer();
    for _ in 0..5 {
        assert_eq!(get_trained_tokenizer().to_bytes(), first.to_bytes());
    }
}

#[test]
fn training_stops_at_the_wanted_token_count() {
    let mut tokenizer = Tokenizer::new();
    tokenizer.add_special_token("<|bos|>").unwrap();
    tokenizer
        .train(
            &[SAMPLE_CODE],
            TrainTokenizerOptions {
                token_count: 280,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(tokenizer.token_count(), 280);

    let mut small = Tokenizer::new();
    small
        .train(
            &["ab"],
            TrainTokenizerOptions {
                token_count: 1_000,
                ..Default::default()
            },
        )
        .unwrap();
    assert_eq!(small.token_count(), 256);
}

#[test]
fn training_never_merges_into_a_special_token() {
    let mut tokenizer = Tokenizer::new();
    let special = tokenizer.add_special_token("ab").unwrap();
    tokenizer
        .train(
            &["abc abc abc abc"],
            TrainTokenizerOptions {
                token_count: 300,
                ..Default::default()
            },
        )
        .unwrap();
    assert!(
        tokenizer
            .encode_plain("abc abc")
            .iter()
            .all(|&id| id != special)
    );
    check_round_trip(&tokenizer, "abc abc ab");
}

#[test]
fn a_trained_tokenizer_makes_fewer_tokens_than_bytes() {
    let tokenizer = get_trained_tokenizer();
    let ids = tokenizer.encode(SAMPLE_CODE);
    assert!(ids.len() * 2 < SAMPLE_CODE.len());
    assert_eq!(
        Tokenizer::new().encode(SAMPLE_CODE).len(),
        SAMPLE_CODE.len()
    );
}

#[test]
fn training_skips_a_merge_that_would_make_a_token_too_long() {
    let long_run = " ".repeat(131_072);
    let texts = [long_run.as_str(), long_run.as_str()];
    let mut tokenizer = Tokenizer::new();
    let result = tokenizer.train(
        &texts,
        TrainTokenizerOptions {
            token_count: 300,
            ..Default::default()
        },
    );
    assert!(result.is_ok());
    for id in 0..tokenizer.token_count() {
        assert!(tokenizer.get_token(id as u16).unwrap().len() <= 65_535);
    }
    check_round_trip(&tokenizer, &long_run);
}
