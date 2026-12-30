
import torch
import torch.nn as nn

from .embeddings import Embeddings
from .transformer import TransformerEncoder


class TabAKModel(nn.Module):
    """
    TabAKの共通Transformerモデル。

    Tokenizerから受け取ったトークンIDをEmbeddingに変換し、
    Transformer Encoderで処理する。

    言語モデルと分類モデルの共通基盤として使用する。

    KV Cacheにも対応する。
    """

    def __init__(
        self,
        vocab_size: int = 16000,
        d_model: int = 256,
        n_heads: int = 4,
        n_layers: int = 4,
        d_ff: int = 1024,
        max_seq_len: int = 512,
        dropout: float = 0.1,
        layer_norm_eps: float = 1e-5,
        padding_idx: int = None,
        use_sdpa: bool = True,
    ):
        super().__init__()

        self.vocab_size = vocab_size
        self.d_model = d_model
        self.max_seq_len = max_seq_len
        self.padding_idx = padding_idx

        self.embeddings = Embeddings(
            vocab_size=vocab_size,
            d_model=d_model,
            max_seq_len=max_seq_len,
            dropout=dropout,
            padding_idx=padding_idx,
        )

        self.transformer = TransformerEncoder(
            n_layers=n_layers,
            d_model=d_model,
            n_heads=n_heads,
            d_ff=d_ff,
            dropout=dropout,
            layer_norm_eps=layer_norm_eps,
            use_sdpa=use_sdpa,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor = None,
        causal: bool = False,
        past_key_values: tuple = None,
        use_cache: bool = False,
    ):
        """
        入力:
            input_ids:
                (batch_size, query_len)

            attention_mask:
                (batch_size, key_len)
                1 = 有効なトークン
                0 = Padding

            causal:
                Trueの場合、未来のトークンを参照しない。

            past_key_values:
                各Transformer層の過去のKV Cache。

            use_cache:
                Trueの場合、更新したKV Cacheも返す。

        出力:
            use_cache=False:
                (batch_size, query_len, d_model)

            use_cache=True:
                (出力テンソル, 更新済みKV Cache)
        """

        if input_ids.dim() != 2:
            raise ValueError(
                "input_idsは2次元テンソルである必要があります。"
            )

        query_len = input_ids.size(1)

        if query_len == 0:
            raise ValueError(
                "input_idsの系列長は1以上である必要があります。"
            )

        # 過去の系列長を取得
        past_len = 0

        if past_key_values is not None:
            if len(past_key_values) != len(
                self.transformer.layers
            ):
                raise ValueError(
                    "past_key_valuesの要素数は"
                    "Transformerの層数と一致する必要があります。"
                )

            if len(past_key_values) > 0:
                first_key = past_key_values[0][0]

                past_len = first_key.size(-2)

                # 各層のキャッシュ長が一致することを確認
                for layer_index, layer_cache in enumerate(
                    past_key_values
                ):
                    if len(layer_cache) != 2:
                        raise ValueError(
                            f"第{layer_index + 1}層の"
                            "KV Cacheの形式が不正です。"
                        )

                    key, value = layer_cache

                    if key.size(-2) != past_len:
                        raise ValueError(
                            "各層のKV Cacheの系列長が"
                            "一致していません。"
                        )

                    if value.size(-2) != past_len:
                        raise ValueError(
                            "KeyとValueの系列長が"
                            "一致していません。"
                        )

        total_len = past_len + query_len

        if total_len > self.max_seq_len:
            raise ValueError(
                f"過去の系列長と今回の系列長の合計 "
                f"{total_len} が最大系列長 "
                f"{self.max_seq_len} を超えています。"
            )

        if attention_mask is not None:
            expected_mask_shape = (
                input_ids.size(0),
                total_len,
            )

            if attention_mask.shape != expected_mask_shape:
                raise ValueError(
                    "attention_maskの形状は"
                    f"{expected_mask_shape}である必要があります。"
                )

        # 過去の系列長から位置埋め込みを開始
        x = self.embeddings(
            input_ids,
            position_offset=past_len,
        )

        # Transformer処理
        if use_cache:
            x, present_key_values = self.transformer(
                x,
                attention_mask=attention_mask,
                causal=causal,
                past_key_values=past_key_values,
                use_cache=True,
            )

            return x, present_key_values

        x = self.transformer(
            x,
            attention_mask=attention_mask,
            causal=causal,
            past_key_values=past_key_values,
            use_cache=False,
        )

        return x

    def get_input_embeddings(self) -> nn.Embedding:
        """
        Token Embedding層を取得する。
        """
        return self.embeddings.token_embedding.embedding

    def resize_token_embeddings(
        self,
        new_vocab_size: int,
    ) -> nn.Embedding:
        """
        語彙数の拡張・縮小に対応する。

        既存トークンのEmbedding重みを可能な限り引き継ぐ。
        """

        if new_vocab_size <= 0:
            raise ValueError(
                "new_vocab_sizeは1以上を指定してください。"
            )

        old_embedding = self.get_input_embeddings()

        if new_vocab_size == self.vocab_size:
            return old_embedding

        new_embedding = nn.Embedding(
            num_embeddings=new_vocab_size,
            embedding_dim=self.d_model,
            padding_idx=self.padding_idx,
            device=old_embedding.weight.device,
            dtype=old_embedding.weight.dtype,
        )

        # 新しいEmbeddingを初期化
        nn.init.normal_(
            new_embedding.weight,
            mean=0.0,
            std=0.02,
        )

        # 既存トークンの重みを引き継ぐ
        num_to_copy = min(
            self.vocab_size,
            new_vocab_size,
        )

        with torch.no_grad():
            new_embedding.weight[:num_to_copy].copy_(
                old_embedding.weight[:num_to_copy]
            )

        self.embeddings.token_embedding.embedding = new_embedding

        self.vocab_size = new_vocab_size

        return new_embedding

