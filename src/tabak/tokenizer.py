
from pathlib import Path
import json
from typing import Iterable, Optional, Union

from tokenizers import Tokenizer
from tokenizers import models, trainers, pre_tokenizers, decoders


class TabAKTokenizer:
    """
    TabAK用 Byte-level BPE Tokenizer。

    文書データと文章化済み表データの両方に共通して使用する。
    """

    def __init__(
        self,
        vocab_size: int = 16000,
        min_frequency: int = 2,
        pad_token: str = "<|pad|>",
        bos_token: str = "<|bos|>",
        eos_token: str = "<|eos|>",
        add_prefix_space: bool = False,
    ):
        if vocab_size < 259:
            raise ValueError(
                "vocab_sizeは259以上を指定してください。"
            )

        if min_frequency < 1:
            raise ValueError(
                "min_frequencyは1以上を指定してください。"
            )

        self.vocab_size = vocab_size
        self.min_frequency = min_frequency
        self.pad_token = pad_token
        self.bos_token = bos_token
        self.eos_token = eos_token
        self.add_prefix_space = add_prefix_space

        self.special_tokens = [
            pad_token,
            bos_token,
            eos_token,
        ]

        self.tokenizer = Tokenizer(
            models.BPE(unk_token=None)
        )

        self.tokenizer.pre_tokenizer = (
            pre_tokenizers.ByteLevel(
                add_prefix_space=add_prefix_space
            )
        )

        self.tokenizer.decoder = decoders.ByteLevel()

        self.is_trained = False

    @classmethod
    def from_config(cls, config):
        """
        TokenizerConfigからTokenizerを作成する。
        """
        return cls(
            vocab_size=config.vocab_size,
            min_frequency=config.min_frequency,
            pad_token=config.pad_token,
            bos_token=config.bos_token,
            eos_token=config.eos_token,
            add_prefix_space=config.add_prefix_space,
        )

    @property
    def pad_token_id(self) -> int:
        return self.tokenizer.token_to_id(
            self.pad_token
        )

    @property
    def bos_token_id(self) -> int:
        return self.tokenizer.token_to_id(
            self.bos_token
        )

    @property
    def eos_token_id(self) -> int:
        return self.tokenizer.token_to_id(
            self.eos_token
        )

    @property
    def actual_vocab_size(self) -> int:
        """
        実際に登録されている語彙数を返す。
        """
        return self.tokenizer.get_vocab_size(
            with_added_tokens=True
        )

    def train(
        self,
        texts: Iterable[str],
        show_progress: bool = True,
    ):
        """
        テキストデータからByte-level BPEを学習する。

        texts:
            学習用テキストのIterable。
            文字列のリストやジェネレータを指定できる。
        """

        if self.is_trained:
            raise RuntimeError(
                "Tokenizerはすでに学習済みです。"
            )

        trainer = trainers.BpeTrainer(
            vocab_size=self.vocab_size,
            min_frequency=self.min_frequency,
            special_tokens=self.special_tokens,
            initial_alphabet=(
                pre_tokenizers.ByteLevel.alphabet()
            ),
            show_progress=show_progress,
        )

        self.tokenizer.train_from_iterator(
            texts,
            trainer=trainer,
        )

        self.is_trained = True

        return self

    def encode(
        self,
        text: str,
        add_bos: bool = False,
        add_eos: bool = False,
        max_length: Optional[int] = None,
        padding: bool = False,
        truncation: bool = True,
        return_attention_mask: bool = False,
    ) -> Union[list, dict]:
        """
        テキストをトークンIDに変換する。

        add_bos:
            先頭にBOSを追加する。

        add_eos:
            末尾にEOSを追加する。

        max_length:
            最大系列長。

        padding:
            Trueの場合、max_lengthまでPADで埋める。

        truncation:
            Trueの場合、max_lengthを超えた部分を切り詰める。

        return_attention_mask:
            Trueの場合、attention_maskも返す。
        """

        self._check_trained()

        if not isinstance(text, str):
            raise TypeError("textは文字列で指定してください。")

        if max_length is not None and max_length < 1:
            raise ValueError("max_lengthは1以上を指定してください。")

        encoding = self.tokenizer.encode(
            text,
            add_special_tokens=False,
        )

        input_ids = list(encoding.ids)

        if add_bos:
            input_ids.insert(0, self.bos_token_id)

        if add_eos:
            input_ids.append(self.eos_token_id)

        if max_length is not None:
            if len(input_ids) > max_length:
                if truncation:
                    input_ids = input_ids[:max_length]
                else:
                    raise ValueError(
                        "入力がmax_lengthを超えています。"
                    )

        attention_mask = [1] * len(input_ids)

        if padding:
            if max_length is None:
                raise ValueError(
                    "padding=Trueの場合はmax_lengthを指定してください。"
                )

            padding_length = max_length - len(input_ids)

            input_ids.extend(
                [self.pad_token_id] * padding_length
            )

            attention_mask.extend(
                [0] * padding_length
            )

        if return_attention_mask:
            return {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
            }

        return input_ids

    def decode(
        self,
        token_ids: list,
        skip_special_tokens: bool = True,
    ) -> str:
        """
        トークンIDをテキストに復元する。
        """

        self._check_trained()

        return self.tokenizer.decode(
            token_ids,
            skip_special_tokens=skip_special_tokens,
        )

    def encode_batch(
        self,
        texts: list,
        max_length: Optional[int] = None,
        padding: bool = True,
        add_bos: bool = False,
        add_eos: bool = False,
    ) -> dict:
        """
        複数のテキストをまとめてトークン化する。

        padding=Trueの場合、
        バッチ内の最長系列に合わせてPaddingする。
        """

        self._check_trained()

        if not texts:
            raise ValueError(
                "textsに1件以上のテキストを指定してください。"
            )

        if max_length is not None and max_length < 1:
            raise ValueError(
                "max_lengthは1以上を指定してください。"
            )

        encoded = [
            self.encode(
                text,
                add_bos=add_bos,
                add_eos=add_eos,
                max_length=max_length,
                truncation=True,
            )
            for text in texts
        ]

        if padding:
            target_length = (
                max_length
                if max_length is not None
                else max(len(ids) for ids in encoded)
            )

            for ids in encoded:
                if len(ids) < target_length:
                    ids.extend(
                        [self.pad_token_id]
                        * (target_length - len(ids))
                    )

        attention_masks = [
            [
                0 if token_id == self.pad_token_id else 1
                for token_id in ids
            ]
            for ids in encoded
        ]

        return {
            "input_ids": encoded,
            "attention_mask": attention_masks,
        }

    def save(self, path: Union[str, Path]):
        """
        Tokenizer本体と設定情報を保存する。
        """

        self._check_trained()

        output_dir = Path(path)
        output_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        self.tokenizer.save(
            str(output_dir / "tokenizer.json")
        )

        config = {
            "vocab_size": self.vocab_size,
            "actual_vocab_size": self.actual_vocab_size,
            "min_frequency": self.min_frequency,
            "pad_token": self.pad_token,
            "bos_token": self.bos_token,
            "eos_token": self.eos_token,
            "add_prefix_space": self.add_prefix_space,
        }

        with open(
            output_dir / "tokenizer_config.json",
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(
                config,
                file,
                ensure_ascii=False,
                indent=4,
            )

    @classmethod
    def load(cls, path: Union[str, Path]):
        """
        保存済みTokenizerを読み込む。
        """

        input_dir = Path(path)

        tokenizer_path = input_dir / "tokenizer.json"
        config_path = input_dir / "tokenizer_config.json"

        if not tokenizer_path.exists():
            raise FileNotFoundError(
                f"Tokenizerファイルがありません: {tokenizer_path}"
            )

        if not config_path.exists():
            raise FileNotFoundError(
                f"設定ファイルがありません: {config_path}"
            )

        with open(
            config_path,
            "r",
            encoding="utf-8",
        ) as file:
            config = json.load(file)

        instance = cls(
            vocab_size=config["vocab_size"],
            min_frequency=config["min_frequency"],
            pad_token=config["pad_token"],
            bos_token=config["bos_token"],
            eos_token=config["eos_token"],
            add_prefix_space=config["add_prefix_space"],
        )

        instance.tokenizer = Tokenizer.from_file(
            str(tokenizer_path)
        )

        instance.is_trained = True

        return instance

    def _check_trained(self):
        """
        学習済みかどうかを確認する。
        """

        if not self.is_trained:
            raise RuntimeError(
                "Tokenizerが未学習です。先にtrain()を実行してください。"
            )

