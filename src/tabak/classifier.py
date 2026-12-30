
import torch
import torch.nn as nn

from .model import TabAKModel


class ClassificationHead(nn.Module):
    """
    Transformerの出力を分類用のLogitsに変換する。
    """

    def __init__(
        self,
        d_model: int,
        num_classes: int,
        dropout: float = 0.1,
    ):
        super().__init__()

        if num_classes < 2:
            raise ValueError(
                "num_classesは2以上を指定してください。"
            )

        self.dropout = nn.Dropout(dropout)

        self.classifier = nn.Linear(
            d_model,
            num_classes,
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        x = self.dropout(x)
        return self.classifier(x)


class TabAKClassifier(nn.Module):
    """
    TabAKの文章分類モデル。

    共通Transformerモデルを利用し、
    Classification Headで分類する。

    文書データと文章化済み表データの
    両方に使用できる。
    """

    def __init__(
        self,
        model: TabAKModel,
        num_classes: int = 2,
        pooling: str = "eos",
        dropout: float = 0.1,
        eos_token_id: int = None,
    ):
        super().__init__()

        if pooling not in ("eos", "mean", "last"):
            raise ValueError(
                "poolingはeos、mean、lastのいずれかです。"
            )

        if pooling == "eos" and eos_token_id is None:
            raise ValueError(
                "eos poolingにはeos_token_idが必要です。"
            )

        self.model = model
        self.pooling = pooling
        self.eos_token_id = eos_token_id

        self.classification_head = ClassificationHead(
            d_model=model.d_model,
            num_classes=num_classes,
            dropout=dropout,
        )

    def _pool(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        Transformerの出力から分類用ベクトルを取得する。
        """

        batch_size, seq_len, d_model = hidden_states.shape

        if attention_mask is None:
            attention_mask = torch.ones_like(
                input_ids
            )

        if self.pooling == "eos":
            eos_mask = input_ids.eq(
                self.eos_token_id
            ) & attention_mask.bool()

            eos_counts = eos_mask.sum(dim=1)

            if not torch.all(eos_counts == 1):
                raise ValueError(
                    "各入力には有効なEOSトークンが"
                    "ちょうど1個必要です。"
                )

            positions = eos_mask.long().argmax(dim=1)

            batch_indices = torch.arange(
                batch_size,
                device=hidden_states.device,
            )

            return hidden_states[
                batch_indices,
                positions,
            ]

        if self.pooling == "mean":
            mask = attention_mask.unsqueeze(-1).to(
                hidden_states.dtype
            )

            summed = (hidden_states * mask).sum(dim=1)

            counts = mask.sum(dim=1).clamp(min=1)

            return summed / counts

        if self.pooling == "last":
            positions = attention_mask.sum(dim=1) - 1

            positions = positions.clamp(
                min=0,
                max=seq_len - 1,
            )

            batch_indices = torch.arange(
                batch_size,
                device=hidden_states.device,
            )

            return hidden_states[
                batch_indices,
                positions,
            ]

        raise RuntimeError("未対応のPooling方式です。")

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor = None,
    ) -> torch.Tensor:
        """
        入力:
            input_ids:
                (batch_size, seq_len)

            attention_mask:
                (batch_size, seq_len)

        出力:
            logits:
                (batch_size, num_classes)
        """

        if input_ids.dim() != 2:
            raise ValueError(
                "input_idsは2次元テンソルである必要があります。"
            )

        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)

        if attention_mask.shape != input_ids.shape:
            raise ValueError(
                "attention_maskとinput_idsの形状が一致しません。"
            )

        hidden_states = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            causal=False,
        )

        pooled = self._pool(
            hidden_states=hidden_states,
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        logits = self.classification_head(pooled)

        return logits

