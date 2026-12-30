
import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class MultiHeadAttention(nn.Module):
    """
    Multi-Head Self-Attention。

    PyTorchのScaled Dot Product Attention（SDPA）を利用可能。

    KV Cacheにも対応する。

    past_key_value:
        過去のKeyとValueのタプル。
        形状はそれぞれ
        (batch_size, n_heads, past_seq_len, d_k)。

    use_cache:
        Trueの場合、更新したKeyとValueも返す。
    """

    def __init__(
        self,
        d_model: int,
        n_heads: int,
        dropout: float = 0.1,
        use_sdpa: bool = True,
    ):
        super().__init__()

        if d_model % n_heads != 0:
            raise ValueError(
                "d_modelはn_headsで割り切れる必要があります。"
            )

        if not 0.0 <= dropout < 1.0:
            raise ValueError(
                "dropoutは0以上1未満を指定してください。"
            )

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.dropout = dropout
        self.use_sdpa = use_sdpa

        self.w_q = nn.Linear(d_model, d_model)
        self.w_k = nn.Linear(d_model, d_model)
        self.w_v = nn.Linear(d_model, d_model)
        self.w_o = nn.Linear(d_model, d_model)

        self.attention_dropout = nn.Dropout(dropout)

    def split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape

        x = x.view(
            batch_size,
            seq_len,
            self.n_heads,
            self.d_k,
        )

        return x.transpose(1, 2)

    def combine_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, _, seq_len, _ = x.shape

        x = x.transpose(1, 2).contiguous()

        return x.view(
            batch_size,
            seq_len,
            self.d_model,
        )

    def forward(
        self,
        x: torch.Tensor,
        attention_mask: torch.Tensor = None,
        causal: bool = False,
        past_key_value: tuple = None,
        use_cache: bool = False,
    ):

        batch_size, query_len, _ = x.shape

        # Query・Key・Valueを計算
        q = self.split_heads(self.w_q(x))
        k = self.split_heads(self.w_k(x))
        v = self.split_heads(self.w_v(x))

        # 過去のKey・Valueを取得
        past_len = 0

        if past_key_value is not None:
            past_k, past_v = past_key_value

            expected_shape = (
                batch_size,
                self.n_heads,
            )

            if past_k.shape[:2] != expected_shape:
                raise ValueError(
                    "past_key_valueのKeyの形状が不正です。"
                )

            if past_v.shape[:2] != expected_shape:
                raise ValueError(
                    "past_key_valueのValueの形状が不正です。"
                )

            if past_k.shape != past_v.shape:
                raise ValueError(
                    "過去のKeyとValueの形状が一致していません。"
                )

            if past_k.shape[-1] != self.d_k:
                raise ValueError(
                    "past_key_valueのヘッド次元が不正です。"
                )

            past_len = past_k.size(-2)

            # 過去のKey・Valueと今回のKey・Valueを結合
            k = torch.cat(
                [past_k, k],
                dim=-2,
            )

            v = torch.cat(
                [past_v, v],
                dim=-2,
            )

        key_len = k.size(-2)

        # 更新後のKV Cache
        present_key_value = (k, v)

        # Attention Mask
        mask = None

        if attention_mask is not None:
            if attention_mask.shape != (
                batch_size,
                key_len,
            ):
                raise ValueError(
                    "attention_maskの形状は"
                    "(batch_size, key_len)である必要があります。"
                )

            mask = attention_mask.bool()[:, None, None, :]

        # Causal Mask
        causal_mask = None

        if causal:
            # Queryの位置は過去の系列長から始まる。
            # そのため、Key側の位置との関係でマスクを作る。
            query_positions = (
                torch.arange(
                    query_len,
                    device=x.device,
                )
                + past_len
            )

            key_positions = torch.arange(
                key_len,
                device=x.device,
            )

            causal_mask = (
                key_positions[None, :]
                <= query_positions[:, None]
            )[None, None, :, :]

        # SDPAを利用する場合
        if self.use_sdpa:

            # Causal MaskとPadding Maskを結合
            if causal_mask is not None and mask is not None:
                mask = mask & causal_mask

                use_causal = False

            elif causal_mask is not None:
                # キャッシュありの場合も明示的なマスクを使用
                if past_len > 0:
                    mask = causal_mask
                    use_causal = False
                else:
                    use_causal = True

            else:
                use_causal = False

            output = F.scaled_dot_product_attention(
                q,
                k,
                v,
                attn_mask=mask,
                dropout_p=(
                    self.dropout if self.training else 0.0
                ),
                is_causal=use_causal,
            )

        # 通常のAttentionを利用する場合
        else:
            scores = torch.matmul(
                q,
                k.transpose(-2, -1),
            ) / math.sqrt(self.d_k)

            if causal_mask is not None:
                scores = scores.masked_fill(
                    ~causal_mask,
                    float("-inf"),
                )

            if mask is not None:
                scores = scores.masked_fill(
                    ~mask,
                    float("-inf"),
                )

            attention_weights = F.softmax(
                scores,
                dim=-1,
            )

            attention_weights = self.attention_dropout(
                attention_weights
            )

            output = torch.matmul(
                attention_weights,
                v,
            )

        output = self.combine_heads(output)

        output = self.w_o(output)

        if use_cache:
            return output, present_key_value

        return output

