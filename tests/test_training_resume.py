
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from tabak.training import Trainer
from tabak.sampler import ResumableSampler


class InterruptibleModel(nn.Module):
    """指定回数目のforwardで意図的に中断するテスト用モデル。"""

    def __init__(self, fail_on_call=None):
        super().__init__()
        self.linear = nn.Linear(2, 2)
        self.fail_on_call = fail_on_call
        self.forward_calls = 0

    def forward(self, input_ids, attention_mask=None):
        self.forward_calls += 1

        if self.forward_calls == self.fail_on_call:
            raise RuntimeError("Intentional training interruption")

        return self.linear(input_ids)


def create_trainer(model):
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=0.001,
    )

    return Trainer(
        model=model,
        loss_fn=nn.CrossEntropyLoss(),
        optimizer=optimizer,
        task="classification",
        gradient_accumulation_steps=1,
        device=torch.device("cpu"),
    )


def test_training_resume_from_mid_epoch(tmp_path):
    torch.manual_seed(42)

    inputs = torch.randn(8, 2)
    labels = torch.randint(0, 2, (8,))

    dataset = TensorDataset(inputs, labels)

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

    checkpoint_path = tmp_path / "training_checkpoint.pt"

    # 3回目のforwardで意図的に学習を中断する。
    interrupted_model = InterruptibleModel(
        fail_on_call=3,
    )
    interrupted_trainer = create_trainer(interrupted_model)

    try:
        interrupted_trainer.fit(
            train_loader=loader,
            epochs=1,
            checkpoint_path=str(checkpoint_path),
            save_steps=2,
        )
    except RuntimeError as error:
        assert str(error) == "Intentional training interruption"
    else:
        raise AssertionError("学習が意図した位置で中断されませんでした。")

    assert checkpoint_path.is_file()

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["epoch"] == 0
    assert checkpoint["step"] == 2
    assert checkpoint["sampler_state"]["position"] == 4

    # 新しいモデルとTrainerで途中から再開する。
    resumed_model = InterruptibleModel()
    resumed_trainer = create_trainer(resumed_model)

    resumed_sampler = ResumableSampler(
        dataset,
        shuffle=True,
        seed=42,
    )

    resumed_loader = DataLoader(
        dataset,
        batch_size=2,
        sampler=resumed_sampler,
        num_workers=0,
    )

    history = resumed_trainer.fit(
        train_loader=resumed_loader,
        epochs=1,
        checkpoint_path=str(checkpoint_path),
        save_steps=2,
        resume_from=str(checkpoint_path),
    )

    assert resumed_trainer.global_step == 4
    assert len(history["train_loss"]) == 1

    final_checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    assert final_checkpoint["epoch"] == 1
    assert final_checkpoint["step"] == 4

    print("Training resume test: PASSED")
    print("Final epoch:", final_checkpoint["epoch"])
    print("Final step:", final_checkpoint["step"])

def test_cuda_amp_training_resume(tmp_path):
    """CUDA AMPを有効にした学習の中断・再開を検証する。"""

    if not torch.cuda.is_available():
        print("CUDA is not available. Test skipped.")
        return

    torch.manual_seed(42)
    torch.cuda.manual_seed_all(42)

    inputs = torch.randn(8, 2)
    labels = torch.randint(0, 2, (8,))

    dataset = TensorDataset(inputs, labels)

    checkpoint_path = tmp_path / "cuda_amp_checkpoint.pt"

    # CUDA AMPを有効にして学習を中断する。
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

    interrupted_model = InterruptibleModel(
        fail_on_call=3,
    ).cuda()

    optimizer = torch.optim.AdamW(
        interrupted_model.parameters(),
        lr=0.001,
    )

    interrupted_trainer = Trainer(
        model=interrupted_model,
        loss_fn=nn.CrossEntropyLoss(),
        optimizer=optimizer,
        task="classification",
        device=torch.device("cuda"),
        use_amp=True,
    )

    assert interrupted_trainer.use_amp
    assert interrupted_trainer.scaler.is_enabled()

    try:
        interrupted_trainer.fit(
            train_loader=loader,
            epochs=1,
            checkpoint_path=str(checkpoint_path),
            save_steps=2,
        )
    except RuntimeError as error:
        assert str(error) == "Intentional training interruption"
    else:
        raise AssertionError("学習が意図した位置で中断されませんでした。")

    assert checkpoint_path.is_file()

    checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    assert checkpoint["epoch"] == 0
    assert checkpoint["step"] == 2
    assert checkpoint["sampler_state"]["position"] == 4
    assert checkpoint["scaler_state_dict"] is not None

    saved_scaler_state = checkpoint["scaler_state_dict"]

    # 新しいモデルとTrainerでCUDA AMP学習を再開する。
    resumed_model = InterruptibleModel().cuda()

    resumed_optimizer = torch.optim.AdamW(
        resumed_model.parameters(),
        lr=0.001,
    )

    resumed_trainer = Trainer(
        model=resumed_model,
        loss_fn=nn.CrossEntropyLoss(),
        optimizer=resumed_optimizer,
        task="classification",
        device=torch.device("cuda"),
        use_amp=True,
    )

    resumed_sampler = ResumableSampler(
        dataset,
        shuffle=True,
        seed=42,
    )

    resumed_loader = DataLoader(
        dataset,
        batch_size=2,
        sampler=resumed_sampler,
        num_workers=0,
    )

    history = resumed_trainer.fit(
        train_loader=resumed_loader,
        epochs=1,
        checkpoint_path=str(checkpoint_path),
        save_steps=2,
        resume_from=str(checkpoint_path),
    )

    assert resumed_trainer.use_amp
    assert resumed_trainer.scaler.is_enabled()

    # GradScalerの設定値が復元され、
    # 再開後の2回の更新が反映されたことを確認する。
    resumed_scaler_state = resumed_trainer.scaler.state_dict()

    for key, value in saved_scaler_state.items():
        if key == "_growth_tracker":
            assert (
                resumed_scaler_state[key]
                == value + 2
            )
        else:
            assert resumed_scaler_state[key] == value

    assert resumed_trainer.global_step == 4
    assert len(history["train_loss"]) == 1

    final_checkpoint = torch.load(
        checkpoint_path,
        map_location="cpu",
        weights_only=True,
    )

    assert final_checkpoint["epoch"] == 1
    assert final_checkpoint["step"] == 4

    print("CUDA AMP training resume test: PASSED")
    print("Final epoch:", final_checkpoint["epoch"])
    print("Final step:", final_checkpoint["step"])
