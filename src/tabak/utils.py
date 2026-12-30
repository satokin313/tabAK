import random
import os
from pathlib import Path
from typing import Optional

import numpy as np
import torch


def set_seed(seed: int = 42) -> None:
    """
    Python、NumPy、PyTorchの乱数シードを固定する。
    実験結果の再現性を高めるために使用する。
    """
    random.seed(seed)
    np.random.seed(seed)

    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def get_device(device: str = "auto") -> torch.device:
    """
    使用する計算デバイスを決定する。

    auto: CUDAが利用可能ならGPU、そうでなければCPU
    cuda: GPUを指定
    cpu : CPUを指定
    """
    if device == "auto":
        return torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    if device == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(
                "CUDAが指定されましたが、利用可能なGPUがありません。"
            )
        return torch.device("cuda")

    if device == "cpu":
        return torch.device("cpu")

    raise ValueError(
        "deviceは 'auto'、'cuda'、'cpu' のいずれかを指定してください。"
    )


def count_parameters(model: torch.nn.Module) -> int:
    """
    モデルの学習可能なパラメータ数を返す。
    """
    return sum(
        parameter.numel()
        for parameter in model.parameters()
        if parameter.requires_grad
    )


def ensure_dir(path: str | Path) -> Path:
    """
    指定したディレクトリが存在しない場合は作成する。
    """
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def save_json(
    data: dict,
    path: str | Path,
    indent: int = 4,
) -> None:
    """
    Pythonの辞書をJSONファイルとして保存する。
    """
    import json

    output_path = Path(path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with output_path.open("w", encoding="utf-8") as file:
        json.dump(
            data,
            file,
            ensure_ascii=False,
            indent=indent,
        )


def load_json(path: str | Path) -> dict:
    """
    JSONファイルを読み込み、Pythonの辞書として返す。
    """
    import json

    input_path = Path(path)

    with input_path.open("r", encoding="utf-8") as file:
        return json.load(file)


def get_num_workers(
    requested_workers: Optional[int] = None,
) -> int:
    """
    DataLoaderで使用するワーカー数を決定する。
    """
    cpu_count = os.cpu_count() or 1

    if requested_workers is None:
        return min(4, cpu_count)

    if requested_workers < 0:
        raise ValueError(
            "requested_workersは0以上を指定してください。"
        )

    return min(requested_workers, cpu_count)
