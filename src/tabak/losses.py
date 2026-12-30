
import torch
import torch.nn as nn
import torch.nn.functional as F


class LanguageModelLoss(nn.Module):
    """
    言語モデル用のCross Entropy Loss。

    予測位置と正解トークンの位置を1つずらして
    次トークン予測を学習する。
    """

    def __init__(
        self,
        ignore_index: int = -100,
        label_smoothing: float = 0.0,
    ):
        super().__init__()

        self.ignore_index = ignore_index
        self.label_smoothing = label_smoothing

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:

        if logits.dim() != 3:
            raise ValueError(
                "logitsは(batch, seq_len, vocab_size)の"
                "3次元テンソルである必要があります。"
            )

        if labels.dim() != 2:
            raise ValueError(
                "labelsは(batch, seq_len)の"
                "2次元テンソルである必要があります。"
            )

        if logits.shape[:2] != labels.shape:
            raise ValueError(
                "logitsとlabelsのバッチ数・系列長が一致しません。"
            )

        # 次トークン予測のため、位置を1つずらす
        shift_logits = logits[:, :-1, :].contiguous()
        shift_labels = labels[:, 1:].contiguous()

        if shift_logits.numel() == 0:
            raise ValueError(
                "系列長は2以上である必要があります。"
            )

        return F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_labels.view(-1),
            ignore_index=self.ignore_index,
            label_smoothing=self.label_smoothing,
        )


class ClassificationLoss(nn.Module):
    """
    分類用のCross Entropy Loss。
    """

    def __init__(
        self,
        weight: torch.Tensor = None,
        label_smoothing: float = 0.0,
        ignore_index: int = -100,
    ):
        super().__init__()

        self.register_buffer(
            "weight",
            weight,
        )

        self.label_smoothing = label_smoothing
        self.ignore_index = ignore_index

    def forward(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:

        if logits.dim() != 2:
            raise ValueError(
                "logitsは(batch, num_classes)の"
                "2次元テンソルである必要があります。"
            )

        if labels.dim() != 1:
            raise ValueError(
                "labelsは(batch,)の1次元テンソルである必要があります。"
            )

        if logits.size(0) != labels.size(0):
            raise ValueError(
                "logitsとlabelsのバッチ数が一致しません。"
            )

        return F.cross_entropy(
            logits,
            labels.long(),
            weight=self.weight,
            ignore_index=self.ignore_index,
            label_smoothing=self.label_smoothing,
        )


def get_loss(
    task: str,
    **kwargs,
) -> nn.Module:
    """
    タスクに応じた損失関数を取得する。

    task:
        "language_model"
        "classification"
    """

    if task == "language_model":
        return LanguageModelLoss(**kwargs)

    if task == "classification":
        return ClassificationLoss(**kwargs)

    raise ValueError(
        "taskはlanguage_modelまたはclassificationを指定してください。"
    )

