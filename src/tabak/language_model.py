
import torch
import torch.nn as nn

from .model import TabAKModel


class TabAKLanguageModel(nn.Module):
    """
    TabAKの自己回帰型言語モデル。

    入力された文章から次のトークンを予測する。

    共通Transformerモデルを利用し、
    言語モデル専用の出力層を追加する。
    """

    def __init__(
        self,
        model: TabAKModel,
        tie_word_embeddings: bool = True,
    ):
        super().__init__()

        self.model = model
        self.vocab_size = model.vocab_size
        self.d_model = model.d_model
        self.tie_word_embeddings = tie_word_embeddings

        self.lm_head = nn.Linear(
            self.d_model,
            self.vocab_size,
            bias=False,
        )

        if self.tie_word_embeddings:
            self.tie_weights()

    def tie_weights(self):
        """
        Token Embeddingと出力層の重みを共有する。
        """

        self.lm_head.weight = (
            self.model.get_input_embeddings().weight
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor = None,
        past_key_values: tuple = None,
        use_cache: bool = False,
    ):
        """
        入力:
            input_ids:
                (batch_size, seq_len)

            attention_mask:
                (batch_size, total_seq_len)
                1 = 有効なトークン
                0 = Padding

            past_key_values:
                Transformer各層の過去のKey/Value

            use_cache:
                Trueの場合、更新されたKey/Valueも返す。

        出力:
            use_cache=False:
                logits
                (batch_size, seq_len, vocab_size)

            use_cache=True:
                (logits, present_key_values)
        """

        model_output = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            causal=True,
            past_key_values=past_key_values,
            use_cache=use_cache,
        )

        if use_cache:
            hidden_states, present_key_values = model_output
        else:
            hidden_states = model_output

        logits = self.lm_head(hidden_states)

        if use_cache:
            return logits, present_key_values

        return logits

    def resize_token_embeddings(
        self,
        new_vocab_size: int,
    ):
        """
        Tokenizerの語彙数変更に合わせて、
        EmbeddingとLanguage Modeling Headを拡張する。
        """

        old_vocab_size = self.vocab_size

        if new_vocab_size == old_vocab_size:
            return

        if new_vocab_size <= 0:
            raise ValueError(
                "new_vocab_sizeは1以上を指定してください。"
            )

        old_head_weight = self.lm_head.weight

        # 共通モデル側のEmbeddingを拡張
        new_embedding = self.model.resize_token_embeddings(
            new_vocab_size
        )

        # 新しい出力層を作成
        new_lm_head = nn.Linear(
            self.d_model,
            new_vocab_size,
            bias=False,
            device=old_head_weight.device,
            dtype=old_head_weight.dtype,
        )

        nn.init.normal_(
            new_lm_head.weight,
            mean=0.0,
            std=0.02,
        )

        # 既存の出力層の重みを引き継ぐ
        num_to_copy = min(
            old_vocab_size,
            new_vocab_size,
        )

        with torch.no_grad():
            new_lm_head.weight[:num_to_copy].copy_(
                old_head_weight[:num_to_copy]
            )

        self.lm_head = new_lm_head
        self.vocab_size = new_vocab_size

        # Weight Tyingを再設定
        if self.tie_word_embeddings:
            self.tie_weights()

    def get_input_embeddings(self) -> nn.Embedding:
        """
        入力Embedding層を取得する。
        """
        return self.model.get_input_embeddings()

    def get_output_embeddings(self) -> nn.Linear:
        """
        言語モデル出力層を取得する。
        """
        return self.lm_head

