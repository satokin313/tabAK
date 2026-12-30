
import random
import warnings
from pathlib import Path
from dataclasses import asdict, is_dataclass

import numpy as np
import torch


CHECKPOINT_VERSION = 2


def _config_to_dict(config):
    """設定オブジェクトを辞書に変換する。"""
    if config is None:
        return None

    if isinstance(config, dict):
        return config

    if is_dataclass(config):
        return asdict(config)

    if hasattr(config, "to_dict"):
        return config.to_dict()

    raise TypeError(
        "config must be a dict, dataclass, or have a to_dict() method."
    )


def _capture_rng_state():
    """各ライブラリの乱数状態を取得する。"""
    numpy_state = np.random.get_state()

    state = {
        "python": random.getstate(),
        "numpy": {
            "algorithm": numpy_state[0],
            "keys": numpy_state[1].tolist(),
            "position": numpy_state[2],
            "has_gauss": numpy_state[3],
            "cached_gaussian": numpy_state[4],
        },
        "torch": torch.get_rng_state(),
    }

    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()

    return state


def _restore_rng_state(state):
    """保存されていた各ライブラリの乱数状態を復元する。"""
    if "python" in state:
        random.setstate(state["python"])

    if "numpy" in state:
        numpy_state = state["numpy"]

        np.random.set_state(
            (
                numpy_state["algorithm"],
                np.asarray(numpy_state["keys"], dtype=np.uint32),
                numpy_state["position"],
                numpy_state["has_gauss"],
                numpy_state["cached_gaussian"],
            )
        )

    if "torch" in state:
        torch.set_rng_state(state["torch"].cpu())

    if "cuda" in state:
        cuda_states = state["cuda"]

        if torch.cuda.is_available():
            if len(cuda_states) == torch.cuda.device_count():
                cuda_states = [
                    rng_state.detach().to(device="cpu", dtype=torch.uint8)
                    for rng_state in cuda_states
                ]
                torch.cuda.set_rng_state_all(cuda_states)
            else:
                warnings.warn(
                    "CUDA device count differs from the saved checkpoint. "
                    "CUDA RNG state was not restored.",
                    RuntimeWarning,
                )

def save_checkpoint(
    path,
    model,
    optimizer=None,
    scheduler=None,
    epoch=None,
    step=None,
    metrics=None,
    config=None,
    scaler=None,
    sampler_state=None,
    save_rng_state=True,
):
    """
    学習状態をCheckpointとして保存する。

    sampler_stateには、Samplerのstate_dict()など、
    weights_only=Trueで読み込めるデータを渡す。
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    checkpoint = {
        "checkpoint_version": CHECKPOINT_VERSION,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": (
            optimizer.state_dict() if optimizer is not None else None
        ),
        "scheduler_state_dict": (
            scheduler.state_dict() if scheduler is not None else None
        ),
        "scaler_state_dict": (
            scaler.state_dict() if scaler is not None else None
        ),
        "epoch": epoch,
        "step": step,
        "metrics": metrics,
        "config": _config_to_dict(config),
        "sampler_state": sampler_state,
        "rng_state": (
            _capture_rng_state() if save_rng_state else None
        ),
    }

    # 保存中の中断によるCheckpoint破損を防ぐため、一時ファイルを使う。
    temp_path = path.with_name(path.name + ".tmp")

    try:
        torch.save(checkpoint, temp_path)
        temp_path.replace(path)
    except Exception:
        if temp_path.exists():
            temp_path.unlink()
        raise

    return path


def load_checkpoint(
    path,
    model,
    optimizer=None,
    scheduler=None,
    map_location="cpu",
    strict=True,
    scaler=None,
    restore_rng_state=False,
):
    """
    Checkpointから学習状態を読み込む。

    restore_rng_state=Trueの場合、保存されていた乱数状態も復元する。

    sampler_stateは戻り値の辞書から取得し、
    Trainer側でSamplerに復元する。
    """
    path = Path(path)

    if not path.is_file():
        raise FileNotFoundError(
            f"Checkpoint not found: {path}"
        )

    checkpoint = torch.load(
        path,
        map_location=map_location,
        weights_only=True,
    )

    if not isinstance(checkpoint, dict):
        raise ValueError("Invalid checkpoint format.")

    if "model_state_dict" not in checkpoint:
        raise KeyError(
            "Checkpoint does not contain 'model_state_dict'."
        )

    version = checkpoint.get("checkpoint_version", 1)

    if version not in (1, 2):
        raise ValueError(
            f"Unsupported checkpoint version: {version}"
        )

    model.load_state_dict(
        checkpoint["model_state_dict"],
        strict=strict,
    )

    if (
        optimizer is not None
        and checkpoint.get("optimizer_state_dict") is not None
    ):
        optimizer.load_state_dict(
            checkpoint["optimizer_state_dict"]
        )

    if (
        scheduler is not None
        and checkpoint.get("scheduler_state_dict") is not None
    ):
        scheduler.load_state_dict(
            checkpoint["scheduler_state_dict"]
        )

    if (
        scaler is not None
        and checkpoint.get("scaler_state_dict") is not None
    ):
        scaler.load_state_dict(
            checkpoint["scaler_state_dict"]
        )

    if restore_rng_state:
        rng_state = checkpoint.get("rng_state")

        if rng_state is None:
            warnings.warn(
                "This checkpoint does not contain RNG state.",
                RuntimeWarning,
            )
        else:
            _restore_rng_state(rng_state)

    return checkpoint

