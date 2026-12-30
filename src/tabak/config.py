
"""
tabAK : Configuration

tabAK全体で共通して使用する設定を管理する。

設定の種類
-----------
1. TokenizerConfig : Byte-level BPE Tokenizer
2. ModelConfig     : Transformerモデル
3. ClassifierConfig: 分類モデル
4. TrainingConfig  : 学習
5. GenerationConfig: 文章生成
6. TabAKConfig     : 全体設定
"""

from dataclasses import dataclass, field, asdict
from typing import Optional, Tuple


# ============================================================
# 1. Tokenizerの設定
# ============================================================

@dataclass
class TokenizerConfig:
    """Byte-level BPE Tokenizerの設定"""

    # 語彙数
    vocab_size: int = 16000

    # 学習時に使用する最小出現頻度
    min_frequency: int = 2

    # 特殊トークン
    pad_token: str = "<|pad|>"
    bos_token: str = "<|bos|>"
    eos_token: str = "<|eos|>"

    # Byte-level BPEでは未知のバイト列も扱えるため、
    # UNKトークンは必須としない
    unk_token: Optional[str] = None

    # Byte-level BPEの前処理設定
    add_prefix_space: bool = False

    def __post_init__(self):
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be greater than 0.")

        if self.min_frequency <= 0:
            raise ValueError("min_frequency must be greater than 0.")

        special_tokens = [
            self.pad_token,
            self.bos_token,
            self.eos_token,
        ]

        if self.unk_token is not None:
            special_tokens.append(self.unk_token)

        if len(special_tokens) != len(set(special_tokens)):
            raise ValueError("Special tokens must be unique.")


# ============================================================
# 2. Transformerモデルの設定
# ============================================================

@dataclass
class ModelConfig:
    """共通Transformerモデルの設定"""

    # Tokenizerの語彙数と一致させる
    vocab_size: int = 16000

    # Transformerの基本構造
    d_model: int = 256
    n_heads: int = 4
    n_layers: int = 4
    d_ff: int = 1024

    # 最大入力系列長
    max_seq_len: int = 512

    # Dropout
    dropout: float = 0.1

    # Layer Normalization
    layer_norm_eps: float = 1e-5

    # 位置情報の方式
    position_embedding_type: str = "learned"

    # Token EmbeddingとLM Headの重みを共有する
    tie_word_embeddings: bool = True

    # PyTorchのScaled Dot Product Attentionを利用する
    use_sdpa: bool = True

    def __post_init__(self):
        if self.vocab_size <= 0:
            raise ValueError("vocab_size must be greater than 0.")

        if self.d_model <= 0:
            raise ValueError("d_model must be greater than 0.")

        if self.n_heads <= 0:
            raise ValueError("n_heads must be greater than 0.")

        if self.d_model % self.n_heads != 0:
            raise ValueError(
                "d_model must be divisible by n_heads."
            )

        if self.n_layers <= 0:
            raise ValueError("n_layers must be greater than 0.")

        if self.d_ff <= 0:
            raise ValueError("d_ff must be greater than 0.")

        if self.max_seq_len <= 0:
            raise ValueError("max_seq_len must be greater than 0.")

        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be between 0 and 1.")

        if self.layer_norm_eps <= 0:
            raise ValueError("layer_norm_eps must be greater than 0.")

        if self.position_embedding_type not in (
            "learned",
        ):
            raise ValueError(
                "Unsupported position_embedding_type."
            )


# ============================================================
# 3. 分類モデルの設定
# ============================================================

@dataclass
class ClassifierConfig:
    """文章分類モデルの設定"""

    # 分類するクラス数
    num_classes: int = 2

    # 系列情報を集約する方法
    pooling: str = "eos"

    # 分類HeadのDropout
    dropout: float = 0.1

    def __post_init__(self):
        if self.num_classes < 2:
            raise ValueError("num_classes must be at least 2.")

        if self.pooling not in ("eos", "mean", "last"):
            raise ValueError(
                "pooling must be 'eos', 'mean', or 'last'."
            )

        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be between 0 and 1.")


# ============================================================
# 4. 学習の設定
# ============================================================

@dataclass
class TrainingConfig:
    """言語モデル・分類モデル共通の学習設定"""

    # 学習回数
    num_epochs: int = 10

    # バッチサイズ
    batch_size: int = 8

    # 勾配累積回数
    gradient_accumulation_steps: int = 4

    # Optimizerの学習率
    learning_rate: float = 3e-4

    # Weight Decay
    weight_decay: float = 0.01

    # AdamWの設定
    betas: Tuple[float, float] = (0.9, 0.999)
    eps: float = 1e-8

    # Gradient Clipping
    max_grad_norm: float = 1.0

    # Learning Rate Scheduler
    warmup_ratio: float = 0.03

    # 評価間隔（学習ステップ数）
    eval_steps: int = 500

    # Checkpoint保存間隔
    save_steps: int = 500

    # 乱数シード
    seed: int = 42

    # 使用デバイス
    # auto / cuda / cpu
    device: str = "auto"

    # 混合精度学習
    # no / fp16 / bf16
    mixed_precision: str = "fp16"

    # Gradient Checkpointing
    gradient_checkpointing: bool = False

    # DataLoader
    num_workers: int = 0
    pin_memory: bool = True

    def __post_init__(self):
        if self.num_epochs <= 0:
            raise ValueError("num_epochs must be greater than 0.")

        if self.batch_size <= 0:
            raise ValueError("batch_size must be greater than 0.")

        if self.gradient_accumulation_steps <= 0:
            raise ValueError(
                "gradient_accumulation_steps must be greater than 0."
            )

        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be greater than 0.")

        if self.weight_decay < 0:
            raise ValueError("weight_decay cannot be negative.")

        if len(self.betas) != 2:
            raise ValueError("betas must contain two values.")

        if not all(0.0 <= beta < 1.0 for beta in self.betas):
            raise ValueError("Each beta must be in [0, 1).")

        if self.eps <= 0:
            raise ValueError("eps must be greater than 0.")

        if self.max_grad_norm <= 0:
            raise ValueError("max_grad_norm must be greater than 0.")

        if not 0.0 <= self.warmup_ratio < 1.0:
            raise ValueError("warmup_ratio must be in [0, 1).")

        if self.eval_steps <= 0 or self.save_steps <= 0:
            raise ValueError(
                "eval_steps and save_steps must be greater than 0."
            )

        if self.device not in ("auto", "cuda", "cpu"):
            raise ValueError(
                "device must be 'auto', 'cuda', or 'cpu'."
            )

        if self.mixed_precision not in ("no", "fp16", "bf16"):
            raise ValueError(
                "mixed_precision must be 'no', 'fp16', or 'bf16'."
            )

        if self.num_workers < 0:
            raise ValueError("num_workers cannot be negative.")


# ============================================================
# 5. 文章生成の設定
# ============================================================

@dataclass
class GenerationConfig:
    """言語モデルの文章生成設定"""

    # 最大生成トークン数
    max_new_tokens: int = 128

    # Temperature
    temperature: float = 0.8

    # Top-k Sampling
    top_k: int = 50

    # Top-p Sampling
    top_p: float = 0.9

    # Repetition Penalty
    repetition_penalty: float = 1.0

    # Samplingを使用するか
    do_sample: bool = True

    # KV Cacheを使用するか
    use_cache: bool = True

    def __post_init__(self):
        if self.max_new_tokens <= 0:
            raise ValueError(
                "max_new_tokens must be greater than 0."
            )

        if self.temperature <= 0:
            raise ValueError("temperature must be greater than 0.")

        if self.top_k < 0:
            raise ValueError("top_k cannot be negative.")

        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1].")

        if self.repetition_penalty <= 0:
            raise ValueError(
                "repetition_penalty must be greater than 0."
            )


# ============================================================
# 6. tabAK全体の設定
# ============================================================

@dataclass
class TabAKConfig:
    """tabAKで使用する全設定をまとめる"""

    tokenizer: TokenizerConfig = field(
        default_factory=TokenizerConfig
    )

    model: ModelConfig = field(
        default_factory=ModelConfig
    )

    classifier: ClassifierConfig = field(
        default_factory=ClassifierConfig
    )

    training: TrainingConfig = field(
        default_factory=TrainingConfig
    )

    generation: GenerationConfig = field(
        default_factory=GenerationConfig
    )

    def __post_init__(self):
        # TokenizerとTransformerの語彙数を一致させる
        if self.tokenizer.vocab_size != self.model.vocab_size:
            raise ValueError(
                "Tokenizer vocab_size and Model vocab_size "
                "must be identical."
            )

    def to_dict(self) -> dict:
        """全設定を辞書形式に変換する"""

        return asdict(self)

