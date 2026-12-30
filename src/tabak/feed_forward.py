
import torch
import torch.nn as nn


class PositionwiseFeedForward(nn.Module):
    """
    TransformerのPosition-wise Feed Forward Network。

    各トークンのベクトルに対して独立に全結合層を適用する。
    """

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.1,
        activation: str = "gelu",
    ):
        super().__init__()

        if d_model <= 0 or d_ff <= 0:
            raise ValueError(
                "d_modelとd_ffは正の整数を指定してください。"
            )

        if not 0.0 <= dropout < 1.0:
            raise ValueError(
                "dropoutは0以上1未満を指定してください。"
            )

        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)

        if activation == "gelu":
            self.activation = nn.GELU()
        elif activation == "relu":
            self.activation = nn.ReLU()
        elif activation == "silu":
            self.activation = nn.SiLU()
        else:
            raise ValueError(
                "activationはgelu、relu、siluのいずれかです。"
            )

        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        """
        入力:
            (batch_size, seq_len, d_model)

        出力:
            (batch_size, seq_len, d_model)
        """

        x = self.linear1(x)
        x = self.activation(x)
        x = self.dropout(x)
        x = self.linear2(x)

        return x

