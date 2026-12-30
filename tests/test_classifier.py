
import pytest
import torch

from src.tabak import TabAKModel, TabAKClassifier


def test_classifier_output_shape():
    base_model = TabAKModel()

    model = TabAKClassifier(
        base_model,
        num_classes=2,
        pooling="eos",
        eos_token_id=2,
    )

    input_ids = torch.randint(3, 16000, (2, 32))
    input_ids[:, -1] = 2

    attention_mask = torch.ones_like(input_ids)

    logits = model(
        input_ids=input_ids,
        attention_mask=attention_mask,
    )

    assert logits.shape == (2, 2)


def test_classifier_multiclass():
    base_model = TabAKModel()

    model = TabAKClassifier(
        base_model,
        num_classes=5,
        pooling="eos",
        eos_token_id=2,
    )

    input_ids = torch.randint(3, 16000, (2, 32))
    input_ids[:, -1] = 2

    logits = model(input_ids)

    assert logits.shape == (2, 5)


def test_classifier_mean_pooling():
    base_model = TabAKModel()

    model = TabAKClassifier(
        base_model,
        num_classes=3,
        pooling="mean",
    )

    input_ids = torch.randint(3, 16000, (2, 32))

    logits = model(input_ids)

    assert logits.shape == (2, 3)


def test_classifier_invalid_pooling():
    base_model = TabAKModel()

    with pytest.raises(ValueError):
        TabAKClassifier(
            base_model,
            num_classes=2,
            pooling="invalid",
        )


def test_classifier_eos_missing():
    base_model = TabAKModel()

    model = TabAKClassifier(
        base_model,
        num_classes=2,
        pooling="eos",
        eos_token_id=2,
    )

    input_ids = torch.randint(3, 16000, (2, 32))

    with pytest.raises(ValueError):
        model(input_ids)

