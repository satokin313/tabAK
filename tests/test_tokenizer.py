
import pytest

from src.tabak import TabAKTokenizer


@pytest.fixture
def tokenizer():
    return TabAKTokenizer()


def test_tokenizer_initialization(tokenizer):
    assert tokenizer.vocab_size == 16000


def test_tokenizer_train_and_encode():
    tokenizer = TabAKTokenizer()

    texts = [
        "吾輩は猫である。",
        "今日は良い天気です。",
        "TabAK is a language model.",
        "表データを文章として処理します。",
    ] * 20

    tokenizer.train(texts, show_progress=False)

    encoded = tokenizer.encode("吾輩は猫である。")

    assert isinstance(encoded, list)
    assert len(encoded) > 0
    assert all(isinstance(token_id, int) for token_id in encoded)


def test_tokenizer_decode():
    tokenizer = TabAKTokenizer()

    texts = [
        "吾輩は猫である。",
        "今日は良い天気です。",
        "TabAK is a language model.",
    ] * 20

    tokenizer.train(texts, show_progress=False)

    text = "吾輩は猫である。"

    encoded = tokenizer.encode(text)
    decoded = tokenizer.decode(encoded)

    assert decoded == text


def test_tokenizer_save_load(tmp_path):
    tokenizer = TabAKTokenizer()

    texts = [
        "吾輩は猫である。",
        "今日は良い天気です。",
        "TabAK is a language model.",
    ] * 20

    tokenizer.train(texts, show_progress=False)

    save_path = tmp_path / "tokenizer"

    tokenizer.save(str(save_path))

    loaded_tokenizer = TabAKTokenizer.load(str(save_path))

    text = "吾輩は猫である。"

    assert tokenizer.encode(text) == loaded_tokenizer.encode(text)


def test_tokenizer_encode_batch():
    tokenizer = TabAKTokenizer()

    texts = [
        "吾輩は猫である。",
        "今日は良い天気です。",
        "TabAK is a language model.",
    ] * 20

    tokenizer.train(texts, show_progress=False)

    encoded = tokenizer.encode_batch(
        [
            "吾輩は猫である。",
            "今日は良い天気です。",
        ]
    )

    assert isinstance(encoded, dict)

    assert "input_ids" in encoded
    assert "attention_mask" in encoded

    assert len(encoded["input_ids"]) == 2
    assert len(encoded["attention_mask"]) == 2

    assert all(
        isinstance(x, list)
        for x in encoded["input_ids"]
    )

    assert all(
        isinstance(x, list)
        for x in encoded["attention_mask"]
    )

