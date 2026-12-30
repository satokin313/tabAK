
import torch
import torch.nn as nn

from .attention import MultiHeadAttention
from .feed_forward import PositionwiseFeedForward


class TransformerBlock(nn.Module):
    """
    Transformerの1層分のブロック。

    Pre-Layer Normalization方式を採用する。

    KV Cacheにも対応する。
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        layer_norm_eps: float = 1e-5,
        use_sdpa: bool = True,
    ):
        super().__init__()

        self.norm1 = nn.LayerNorm(
            d_model,
            eps=layer_norm_eps,
        )

        self.attention = MultiHeadAttention(
            d_model=d_model,
            n_heads=n_heads,
            dropout=dropout,
            use_sdpa=use_sdpa,
        )

        self.norm2 = nn.LayerNorm(
            d_model,
            eps=layer_norm_eps,
        )

        self.feed_forward = PositionwiseFeedForward(
            d_model=d_model,
            d_ff=d_ff,
            dropout=dropout,
            activation="gelu",
        )

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor = None,
        causal: bool = False,
        past_key_value: tuple = None,
        use_cache: bool = False,
    ):
        """
        入力:
            x:
                (batch_size, seq_len, d_model)

            attention_mask:
                (batch_size, key_len)
                1 = 有効なトークン
                0 = Padding

            causal:
                Trueの場合、未来のトークンを参照しない。

            past_key_value:
                過去のKey・Value。

            use_cache:
                Trueの場合、更新したKV Cacheも返す。

        出力:
            use_cache=False:
                (batch_size, seq_len, d_model)

            use_cache=True:
                (出力テンソル, 更新済みKV Cache)
        """

        # Attention部分
        residual = x

        x = self.norm1(x)

        if use_cache:
            x, present_key_value = self.attention(
                x,
                attention_mask=attention_mask,
                causal=causal,
                past_key_value=past_key_value,
                use_cache=True,
            )
        else:
            x = self.attention(
                x,
                attention_mask=attention_mask,
                causal=causal,
                past_key_value=past_key_value,
                use_cache=False,
            )

        x = self.dropout(x)

        x = residual + x

        # Feed Forward部分
        residual = x

        x = self.norm2(x)

        x = self.feed_forward(x)

        x = self.dropout(x)

        x = residual + x

        if use_cache:
            return x, present_key_value

        return x


class TransformerEncoder(nn.Module):
    """
    TransformerBlockを複数層積み重ねる。

    言語モデル・分類モデルの共通基盤として使用する。

    各層のKV Cacheを個別に管理する。
    """

    def __init__(
        self,
        n_layers: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.1,
        layer_norm_eps: float = 1e-5,
        use_sdpa: bool = True,
    ):
        super().__init__()

        if n_layers <= 0:
            raise ValueError(
                "n_layersは1以上を指定してください。"
            )

        self.layers = nn.ModuleList(
            [
                TransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    d_ff=d_ff,
                    dropout=dropout,
                    layer_norm_eps=layer_norm_eps,
                    use_sdpa=use_sdpa,
                )
                for _ in range(n_layers)
            ]
        )

        self.final_norm = nn.LayerNorm(
            d_model,
            eps=layer_norm_eps,
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor = None,
        causal: bool = False,
        past_key_values: tuple = None,
        use_cache: bool = False,
    ):
        """
        複数のTransformerBlockを順番に適用する。

        past_key_values:
            各Transformer層の過去のKV Cache。
            層数と同じ要素数を持つタプル。

        use_cache:
            Trueの場合、各層の更新済みKV Cacheを返す。
        """

        if past_key_values is not None:
            if len(past_key_values) != len(self.layers):
                raise ValueError(
                    "past_key_valuesの要素数は"
                    "Transformerの層数と一致する必要があります。"
                )

        present_key_values = []

        for layer_index, layer in enumerate(self.layers):

            past_key_value = (
                None
                if past_key_values is None
                else past_key_values[layer_index]
            )

            if use_cache:
                x, present_key_value = layer(
                    x,
                    attention_mask=attention_mask,
                    causal=causal,
                    past_key_value=past_key_value,
                    use_cache=True,
                )

                present_key_values.append(
                    present_key_value
                )

            else:
                x = layer(
                    x,
                    attention_mask=attention_mask,
                    causal=causal,
                    past_key_value=past_key_value,
                    use_cache=False,
                )

        x = self.final_norm(x)

        if use_cache:
            return x, tuple(present_key_values)

        return x

