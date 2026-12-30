
import torch
import pytest

from tabak.config import TabAKConfig
from tabak.model import TabAKModel
from tabak.language_model import TabAKLanguageModel
from tabak.generation import TextGenerator


@pytest.fixture
def language_model():
    config = TabAKConfig()
    mc = config.model

    model = TabAKModel(
        vocab_size=mc.vocab_size,
        d_model=mc.d_model,
        n_heads=mc.n_heads,
        n_layers=mc.n_layers,
        d_ff=mc.d_ff,
        max_seq_len=mc.max_seq_len,
        dropout=mc.dropout,
        layer_norm_eps=mc.layer_norm_eps,
        use_sdpa=mc.use_sdpa,
    )

    lm = TabAKLanguageModel(
        model,
        tie_word_embeddings=mc.tie_word_embeddings,
    )

    return lm


def test_generation_output_shape(language_model):
    generator = TextGenerator(
        model=language_model,
        eos_token_id=2,
        pad_token_id=0,
    )

    input_ids = torch.randint(3, 100, (2, 10))

    result = generator.generate(
        input_ids,
        max_new_tokens=5,
        do_sample=False,
    )

    assert result.shape == (2, 15)


def test_generation_with_kv_cache(language_model):
    generator = TextGenerator(
        model=language_model,
        eos_token_id=2,
        pad_token_id=0,
    )

    input_ids = torch.randint(3, 100, (2, 10))

    result = generator.generate(
        input_ids,
        max_new_tokens=5,
        do_sample=False,
        use_cache=True,
    )

    assert result.shape == (2, 15)


def test_generation_without_kv_cache(language_model):
    generator = TextGenerator(
        model=language_model,
        eos_token_id=2,
        pad_token_id=0,
    )

    input_ids = torch.randint(3, 100, (2, 10))

    result = generator.generate(
        input_ids,
        max_new_tokens=5,
        do_sample=False,
        use_cache=False,
    )

    assert result.shape == (2, 15)


def test_generation_cache_and_no_cache_match(language_model):
    generator = TextGenerator(
        model=language_model,
        eos_token_id=2,
        pad_token_id=0,
    )

    input_ids = torch.randint(3, 100, (2, 10))

    result_cache = generator.generate(
        input_ids.clone(),
        max_new_tokens=10,
        do_sample=False,
        use_cache=True,
    )

    result_no_cache = generator.generate(
        input_ids.clone(),
        max_new_tokens=10,
        do_sample=False,
        use_cache=False,
    )

    assert torch.equal(result_cache, result_no_cache)


def test_generation_zero_new_tokens(language_model):
    generator = TextGenerator(
        model=language_model,
        eos_token_id=2,
        pad_token_id=0,
    )

    input_ids = torch.randint(3, 100, (2, 10))

    result = generator.generate(
        input_ids,
        max_new_tokens=0,
    )

    assert torch.equal(result, input_ids)


def test_generation_invalid_input(language_model):
    generator = TextGenerator(
        model=language_model,
        eos_token_id=2,
        pad_token_id=0,
    )

    input_ids = torch.empty((2, 0), dtype=torch.long)

    with pytest.raises(ValueError):
        generator.generate(input_ids)

