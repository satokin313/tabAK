
import torch

from src.tabak import TabAKModel


def test_model_output_shape():
    model = TabAKModel()

    input_ids = torch.randint(
        0,
        model.vocab_size,
        (2, 32),
    )

    attention_mask = torch.ones_like(input_ids)

    output = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )

    assert output.shape == (2, 32, model.d_model)


def test_model_causal_forward():
    model = TabAKModel()

    input_ids = torch.randint(
        0,
        model.vocab_size,
        (2, 32),
    )

    output = model(
        input_ids=input_ids,
        causal=True,
    )

    assert output.shape == (2, 32, model.d_model)


def test_resize_token_embeddings():
    model = TabAKModel()

    old_weights = (
        model.get_input_embeddings()
        .weight.detach().clone()
    )

    model.resize_token_embeddings(32000)

    assert model.vocab_size == 32000

    new_weights = model.get_input_embeddings().weight

    assert new_weights.shape == (32000, model.d_model)

    assert torch.allclose(
        old_weights,
        new_weights[:old_weights.size(0)],
    )

