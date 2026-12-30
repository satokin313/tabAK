
import torch

from src.tabak import TabAKModel, TabAKLanguageModel


def test_language_model_output_shape():
    base_model = TabAKModel()
    model = TabAKLanguageModel(base_model)

    input_ids = torch.randint(
        0,
        model.vocab_size,
        (2, 32),
    )

    logits = model(input_ids)

    assert logits.shape == (
        2,
        32,
        model.vocab_size,
    )


def test_language_model_weight_tying():
    base_model = TabAKModel()
    model = TabAKLanguageModel(base_model)

    assert (
        model.lm_head.weight
        is base_model.get_input_embeddings().weight
    )


def test_language_model_resize_embeddings():
    base_model = TabAKModel()
    model = TabAKLanguageModel(base_model)

    model.resize_token_embeddings(32000)

    assert model.vocab_size == 32000

    assert model.lm_head.weight.shape == (
        32000,
        base_model.d_model,
    )

    assert (
        model.lm_head.weight
        is base_model.get_input_embeddings().weight
    )


def test_language_model_forward_with_attention_mask():
    base_model = TabAKModel()
    model = TabAKLanguageModel(base_model)

    input_ids = torch.randint(
        0,
        model.vocab_size,
        (2, 32),
    )

    attention_mask = torch.ones_like(input_ids)

    logits = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )

    assert logits.shape == (
        2,
        32,
        model.vocab_size,
    )

