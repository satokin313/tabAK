
import random

import numpy as np
import torch

from tabak.checkpoint import save_checkpoint, load_checkpoint


def test_checkpoint_save_and_load(tmp_path):
    model = torch.nn.Linear(10, 2)
    optimizer = torch.optim.AdamW(model.parameters())

    # optimizerの状態も保存対象にするため、1回更新する。
    x = torch.randn(4, 10)
    y = torch.randn(4, 2)

    loss = torch.nn.functional.mse_loss(model(x), y)
    loss.backward()
    optimizer.step()

    original_model = {
        key: value.clone()
        for key, value in model.state_dict().items()
    }

    original_optimizer = optimizer.state_dict()
    path = tmp_path / "checkpoint.pt"

    save_checkpoint(
        path=path,
        model=model,
        optimizer=optimizer,
        epoch=3,
        step=100,
        metrics={"loss": 0.25},
        sampler_state={"position": 100},
    )

    # モデルのパラメータを変更する。
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.zero_()

    checkpoint = load_checkpoint(
        path=path,
        model=model,
        optimizer=optimizer,
    )

    # モデルの復元を確認する。
    for key, value in model.state_dict().items():
        assert torch.equal(value, original_model[key])

    # 学習状態の復元を確認する。
    assert checkpoint["epoch"] == 3
    assert checkpoint["step"] == 100
    assert checkpoint["metrics"]["loss"] == 0.25
    assert checkpoint["sampler_state"]["position"] == 100

    # optimizerの状態を確認する。
    restored_optimizer = optimizer.state_dict()
    assert restored_optimizer["state"].keys() == original_optimizer["state"].keys()


def test_checkpoint_rng_state_restore(tmp_path):
    model = torch.nn.Linear(2, 1)
    path = tmp_path / "rng_checkpoint.pt"

    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)

    save_checkpoint(
        path=path,
        model=model,
        save_rng_state=True,
    )

    # 保存直後の乱数列を記録する。
    expected_python = random.random()
    expected_numpy = np.random.random()
    expected_torch = torch.rand(1)

    # 乱数状態を別の状態に変更する。
    random.seed(999)
    np.random.seed(999)
    torch.manual_seed(999)

    load_checkpoint(
        path=path,
        model=model,
        restore_rng_state=True,
    )

    # 保存時点からの乱数列に戻っていることを確認する。
    assert random.random() == expected_python
    assert np.random.random() == expected_numpy
    assert torch.equal(torch.rand(1), expected_torch)

