
from typing import Iterator, Optional

import torch
from torch.utils.data import Dataset, Sampler


class ResumableSampler(Sampler[int]):
    """
    学習途中の位置から再開できるSampler。

    シャッフル順序と読み込み位置を保存・復元する。

    注意:
        正確な位置を保存するため、初期実装では
        DataLoaderのnum_workers=0を前提とする。
    """

    def __init__(
        self,
        data_source: Dataset,
        shuffle: bool = True,
        seed: int = 42,
    ):
        self.data_source = data_source
        self.dataset_size = len(data_source)
        self.shuffle = shuffle
        self.seed = seed

        self.epoch = 0
        self.position = 0
        self.permutation = []

        self._create_permutation()

    def _create_permutation(self):
        """現在のepochに対応するデータ順序を作成する。"""

        if self.shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.seed + self.epoch)

            self.permutation = torch.randperm(
                self.dataset_size,
                generator=generator,
            ).tolist()

        else:
            self.permutation = list(range(self.dataset_size))

        self.position = 0

    def set_epoch(self, epoch: int):
        """
        epochを変更する。

        新しいepochでは読み込み位置を先頭に戻す。
        """

        if epoch < 0:
            raise ValueError("epochは0以上にしてください。")

        self.epoch = epoch
        self._create_permutation()

    def __iter__(self) -> Iterator[int]:
        """現在位置からデータのインデックスを返す。"""

        while self.position < self.dataset_size:
            index = self.permutation[self.position]
            self.position += 1
            yield index

    def __len__(self) -> int:
        """まだ読み込んでいないデータ数を返す。"""

        return self.dataset_size - self.position

    def state_dict(self) -> dict:
        """サンプラーの状態を辞書として保存する。"""

        return {
            "dataset_size": self.dataset_size,
            "shuffle": self.shuffle,
            "seed": self.seed,
            "epoch": self.epoch,
            "position": self.position,
            "permutation": self.permutation.copy(),
        }

    def load_state_dict(self, state: dict):
        """保存済みのサンプラー状態を復元する。"""

        if state["dataset_size"] != self.dataset_size:
            raise ValueError(
                "保存時と現在のDatasetサイズが異なります。"
            )

        if state["shuffle"] != self.shuffle:
            raise ValueError(
                "保存時と現在のshuffle設定が異なります。"
            )

        if state["seed"] != self.seed:
            raise ValueError(
                "保存時と現在のseedが異なります。"
            )

        permutation = state["permutation"]

        if (
            len(permutation) != self.dataset_size
            or sorted(permutation) != list(range(self.dataset_size))
        ):
            raise ValueError(
                "保存されたデータ順序が不正です。"
            )

        position = state["position"]

        if not 0 <= position <= self.dataset_size:
            raise ValueError(
                "保存された読み込み位置が不正です。"
            )

        self.epoch = state["epoch"]
        self.position = position
        self.permutation = list(permutation)

