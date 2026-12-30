
import pytest
import torch
from torch.utils.data import TensorDataset, DataLoader

from tabak.sampler import ResumableSampler


def test_sampler_resume():
    dataset = TensorDataset(torch.arange(10))

    sampler = ResumableSampler(
        dataset,
        shuffle=True,
        seed=42,
    )

    loader = DataLoader(
        dataset,
        batch_size=2,
        sampler=sampler,
        num_workers=0,
    )

    iterator = iter(loader)

    next(iterator)
    next(iterator)

    state = sampler.state_dict()

    expected_remaining = torch.cat([
        batch[0] for batch in iterator
    ])

    restored_sampler = ResumableSampler(
        dataset,
        shuffle=True,
        seed=42,
    )
    restored_sampler.load_state_dict(state)

    restored_loader = DataLoader(
        dataset,
        batch_size=2,
        sampler=restored_sampler,
        num_workers=0,
    )

    actual_remaining = torch.cat([
        batch[0] for batch in restored_loader
    ])

    assert torch.equal(
        actual_remaining,
        expected_remaining,
    )


def test_sampler_without_shuffle():
    dataset = TensorDataset(torch.arange(5))

    sampler = ResumableSampler(
        dataset,
        shuffle=False,
    )

    assert list(sampler) == [0, 1, 2, 3, 4]


def test_sampler_rejects_different_dataset_size():
    original_dataset = TensorDataset(torch.arange(10))
    different_dataset = TensorDataset(torch.arange(5))

    original_sampler = ResumableSampler(
        original_dataset,
        seed=42,
    )

    state = original_sampler.state_dict()

    restored_sampler = ResumableSampler(
        different_dataset,
        seed=42,
    )

    with pytest.raises(ValueError):
        restored_sampler.load_state_dict(state)

