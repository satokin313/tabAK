
import torch
import torch.nn as nn


class TokenEmbedding(nn.Module):
    """
    トークンIDをベクトル表現に変換する。
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        padding_idx: int = None,
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=vocab_size,
            embedding_dim=d_model,
            padding_idx=padding_idx,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
    ) -> torch.Tensor:
        return self.embedding(input_ids)


class PositionalEmbedding(nn.Module):
    """
    トークンの位置情報を学習可能なベクトルとして表現する。

    KV Cache使用時はposition_offsetによって
    過去の系列に続く位置情報を取得する。
    """

    def __init__(
        self,
        max_seq_len: int,
        d_model: int,
    ):
        super().__init__()

        self.embedding = nn.Embedding(
            num_embeddings=max_seq_len,
            embedding_dim=d_model,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        position_offset: int = 0,
    ) -> torch.Tensor:
        batch_size, seq_len = input_ids.shape

        if position_offset < 0:
            raise ValueError(
                "position_offsetは0以上である必要があります。"
            )

        end_position = position_offset + seq_len

        if end_position > self.embedding.num_embeddings:
            raise ValueError(
                f"系列位置 {end_position} が最大系列長 "
                f"{self.embedding.num_embeddings} を超えています。"
            )

        position_ids = torch.arange(
            position_offset,
            end_position,
            device=input_ids.device,
        ).unsqueeze(0).expand(batch_size, -1)

        return self.embedding(position_ids)


class Embeddings(nn.Module):
    """
    Token EmbeddingとPositional Embeddingを統合する。

    Transformerへの入力ベクトルを生成する。
    """

    def __init__(
        self,
        vocab_size: int,
        d_model: int,
        max_seq_len: int,
        dropout: float = 0.1,
        padding_idx: int = None,
    ):
        super().__init__()

        if not 0.0 <= dropout < 1.0:
            raise ValueError(
                "dropoutは0以上1未満を指定してください。"
            )

        self.token_embedding = TokenEmbedding(
            vocab_size=vocab_size,
            d_model=d_model,
            padding_idx=padding_idx,
        )

        self.position_embedding = PositionalEmbedding(
            max_seq_len=max_seq_len,
            d_model=d_model,
        )

        self.dropout = nn.Dropout(dropout)

        self.scale = d_model ** 0.5

    def forward(
        self,
        input_ids: torch.Tensor,
        position_offset: int = 0,
    ) -> torch.Tensor:
        """
        input_ids:
            (batch_size, seq_len)

        position_offset:
            位置埋め込みの開始位置。
            KV Cache使用時は過去の系列長を指定する。

        戻り値:
            (batch_size, seq_len, d_model)
        """

        token_vectors = (
            self.token_embedding(input_ids) * self.scale
        )

        position_vectors = self.position_embedding(
            input_ids,
            position_offset=position_offset,
        )

        embeddings = token_vectors + position_vectors

        return self.dropout(embeddings)

