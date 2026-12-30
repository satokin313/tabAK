
import torch
import torch.nn.functional as F


class TextGenerator:
    """
    TabAKLanguageModelを使用した文章生成クラス。

    対応機能:
        - Greedy Decoding
        - Temperature
        - Top-k Sampling
        - Top-p (Nucleus) Sampling
        - Repetition Penalty
        - EOSによる生成終了
        - 生成トークン数の制御
        - KV Cache
    """

    def __init__(
        self,
        model,
        eos_token_id: int,
        pad_token_id: int = None,
        bos_token_id: int = None,
    ):
        self.model = model
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id
        self.bos_token_id = bos_token_id

    def _apply_repetition_penalty(
        self,
        logits: torch.Tensor,
        input_ids: torch.Tensor,
        penalty: float,
    ) -> torch.Tensor:
        """
        既出トークンの確率を抑制する。
        """

        if penalty <= 0:
            raise ValueError(
                "repetition_penaltyは0より大きくしてください。"
            )

        if penalty == 1.0:
            return logits

        for batch_idx in range(input_ids.size(0)):
            previous_tokens = input_ids[batch_idx].unique()

            token_logits = logits[batch_idx, previous_tokens]

            logits[batch_idx, previous_tokens] = torch.where(
                token_logits < 0,
                token_logits * penalty,
                token_logits / penalty,
            )

        return logits

    def _apply_top_k(
        self,
        logits: torch.Tensor,
        top_k: int,
    ) -> torch.Tensor:
        """
        上位top_k個以外のトークンを除外する。
        """

        if top_k <= 0:
            return logits

        top_k = min(top_k, logits.size(-1))

        threshold = torch.topk(
            logits,
            top_k,
            dim=-1,
        ).values[:, -1].unsqueeze(-1)

        return logits.masked_fill(
            logits < threshold,
            float("-inf"),
        )

    def _apply_top_p(
        self,
        logits: torch.Tensor,
        top_p: float,
    ) -> torch.Tensor:
        """
        累積確率がtop_pを超えるトークンを除外する。
        """

        if not 0 < top_p <= 1:
            raise ValueError(
                "top_pは0より大きく1以下にしてください。"
            )

        if top_p == 1.0:
            return logits

        sorted_logits, sorted_indices = torch.sort(
            logits,
            descending=True,
            dim=-1,
        )

        sorted_probs = F.softmax(
            sorted_logits,
            dim=-1,
        )

        cumulative_probs = torch.cumsum(
            sorted_probs,
            dim=-1,
        )

        sorted_indices_to_remove = cumulative_probs > top_p

        sorted_indices_to_remove[:, 1:] = (
            sorted_indices_to_remove[:, :-1].clone()
        )

        sorted_indices_to_remove[:, 0] = False

        indices_to_remove = torch.zeros_like(
            logits,
            dtype=torch.bool,
        )

        indices_to_remove.scatter_(
            dim=-1,
            index=sorted_indices,
            src=sorted_indices_to_remove,
        )

        return logits.masked_fill(
            indices_to_remove,
            float("-inf"),
        )

    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_new_tokens: int = 128,
        temperature: float = 0.8,
        top_k: int = 50,
        top_p: float = 0.9,
        repetition_penalty: float = 1.0,
        do_sample: bool = True,
        use_cache: bool = True,
    ) -> torch.Tensor:
        """
        入力トークン列から文章を生成する。

        Args:
            input_ids:
                (batch_size, seq_len)

            max_new_tokens:
                生成する最大トークン数

            temperature:
                サンプリング時の温度。

            top_k:
                上位k個の候補に制限。

            top_p:
                累積確率による候補制限。

            repetition_penalty:
                既出トークンへのペナルティ。

            do_sample:
                True: 確率的サンプリング
                False: Greedy Decoding

            use_cache:
                True: KV Cacheを使用する。
                False: 毎回系列全体を再計算する。

        Returns:
            生成後のinput_ids
        """

        if input_ids.dim() != 2:
            raise ValueError(
                "input_idsは2次元テンソルにしてください。"
            )

        if input_ids.size(1) == 0:
            raise ValueError(
                "input_idsに少なくとも1つのトークンが必要です。"
            )

        if max_new_tokens < 0:
            raise ValueError(
                "max_new_tokensは0以上にしてください。"
            )

        if temperature <= 0:
            raise ValueError(
                "temperatureは0より大きくしてください。"
            )

        if top_k < 0:
            raise ValueError(
                "top_kは0以上にしてください。"
            )

        if not 0 < top_p <= 1:
            raise ValueError(
                "top_pは0より大きく1以下にしてください。"
            )

        if repetition_penalty <= 0:
            raise ValueError(
                "repetition_penaltyは0より大きくしてください。"
            )

        model = self.model

        try:
            device = next(model.parameters()).device
        except StopIteration:
            raise ValueError(
                "モデルにパラメータがありません。"
            )

        input_ids = input_ids.to(device)

        if self.eos_token_id is not None:
            finished = input_ids[:, -1].eq(
                self.eos_token_id
            )
        else:
            finished = torch.zeros(
                input_ids.size(0),
                dtype=torch.bool,
                device=device,
            )

        was_training = model.training
        model.eval()

        try:
            cache = None

            for _ in range(max_new_tokens):

                max_seq_len = model.model.max_seq_len

                # ==================================================
                # モデル入力の準備
                # ==================================================

                if use_cache and cache is not None:
                    # 過去のKey/Valueを再利用し、
                    # 新しく追加されたトークンだけを入力する。

                    past_len = cache[0][0].size(-2)

                    if past_len < max_seq_len:
                        current_input_ids = input_ids[:, -1:]

                        attention_mask = torch.ones(
                            input_ids.size(0),
                            past_len + 1,
                            dtype=torch.long,
                            device=device,
                        )

                        outputs, cache = model(
                            input_ids=current_input_ids,
                            attention_mask=attention_mask,
                            past_key_values=cache,
                            use_cache=True,
                        )

                    else:
                        # 最大系列長に達した場合は
                        # キャッシュを破棄して再計算する。

                        cache = None

                        current_input_ids = input_ids[:, -max_seq_len:]

                        attention_mask = torch.ones_like(
                            current_input_ids
                        )

                        outputs, cache = model(
                            input_ids=current_input_ids,
                            attention_mask=attention_mask,
                            use_cache=True,
                        )

                else:
                    # 初回Prefill、またはKV Cache無効時

                    current_input_ids = input_ids[:, -max_seq_len:]

                    attention_mask = torch.ones_like(
                        current_input_ids
                    )

                    if use_cache:
                        outputs, cache = model(
                            input_ids=current_input_ids,
                            attention_mask=attention_mask,
                            use_cache=True,
                        )
                    else:
                        outputs = model(
                            input_ids=current_input_ids,
                            attention_mask=attention_mask,
                        )

                # ==================================================
                # 次トークンの予測
                # ==================================================

                next_token_logits = outputs[:, -1, :].float()

                # 繰り返しペナルティ
                next_token_logits = self._apply_repetition_penalty(
                    next_token_logits,
                    input_ids,
                    repetition_penalty,
                )

                if do_sample:
                    next_token_logits = (
                        next_token_logits / temperature
                    )

                    next_token_logits = self._apply_top_k(
                        next_token_logits,
                        top_k,
                    )

                    next_token_logits = self._apply_top_p(
                        next_token_logits,
                        top_p,
                    )

                    probs = F.softmax(
                        next_token_logits,
                        dim=-1,
                    )

                    next_tokens = torch.multinomial(
                        probs,
                        num_samples=1,
                    ).squeeze(-1)

                else:
                    next_tokens = torch.argmax(
                        next_token_logits,
                        dim=-1,
                    )

                # ==================================================
                # EOS処理
                # ==================================================

                if self.eos_token_id is not None:
                    if self.pad_token_id is not None:
                        fill_token_id = self.pad_token_id
                    else:
                        fill_token_id = self.eos_token_id

                    next_tokens = torch.where(
                        finished,
                        torch.full_like(
                            next_tokens,
                            fill_token_id,
                        ),
                        next_tokens,
                    )

                input_ids = torch.cat(
                    [
                        input_ids,
                        next_tokens.unsqueeze(-1),
                    ],
                    dim=-1,
                )

                if self.eos_token_id is not None:
                    finished = finished | (
                        next_tokens == self.eos_token_id
                    )

                    if finished.all():
                        break

        finally:
            model.train(was_training)

        return input_ids

