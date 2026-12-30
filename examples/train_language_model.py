
"""
TabAK: 言語モデルの学習サンプル

文章データをTokenizerでトークン化し、
TabAKLanguageModelを使って次トークン予測を学習する。
"""

from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader

from tabak import (
    TabAKConfig,
    TabAKModel,
    TabAKLanguageModel,
    TabAKTokenizer,
    LanguageModelLoss,
    Trainer,
    save_checkpoint,
    set_seed,
    get_device,
)


# ==================================================
# 1. 基本設定
# ==================================================

set_seed(42)

config = TabAKConfig()
device = get_device()

print(f"Device: {device}")


# ==================================================
# 2. 学習用文章データ
# ==================================================

texts = [
    "吾輩は猫である。名前はまだ無い。",
    "人間というものは、さまざまな考えを持っている。",
    "春になると、庭の草木が少しずつ芽を出す。",
    "私は毎朝、本を読んで新しい知識を学んでいる。",
    "機械学習はデータから規則性を見つける技術である。",
    "深層学習ではニューラルネットワークを使用する。",
    "文章をトークンに分割し、次のトークンを予測する。",
    "TransformerはAttention機構を利用して文章を処理する。",
    "言語モデルは大量の文章を学習することで言語の特徴を獲得する。",
    "モデルの性能を高めるには、適切なデータと学習方法が重要である。",
]


# ==================================================
# 3. Tokenizerの学習
# ==================================================

tokenizer = TabAKTokenizer.from_config(config.tokenizer)

tokenizer.train(
    texts,
    show_progress=False,
)

print(f"Vocabulary size: {tokenizer.actual_vocab_size}")

pad_token_id = tokenizer.pad_token_id


# ==================================================
# 4. Dataset
# ==================================================

class LanguageModelDataset(Dataset):

    def __init__(
        self,
        texts,
        tokenizer,
        max_length,
    ):
        self.texts = texts
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):

        encoded = self.tokenizer.encode(
            self.texts[index],
            add_bos=True,
            add_eos=True,
            max_length=self.max_length,
            padding=True,
            return_attention_mask=True,
        )

        input_ids = torch.tensor(
            encoded["input_ids"],
            dtype=torch.long,
        )

        attention_mask = torch.tensor(
            encoded["attention_mask"],
            dtype=torch.long,
        )

        # Padding部分は損失計算から除外する
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


# ==================================================
# 5. DataLoader
# ==================================================

dataset = LanguageModelDataset(
    texts=texts,
    tokenizer=tokenizer,
    max_length=128,
)

dataloader = DataLoader(
    dataset,
    batch_size=config.training.batch_size,
    shuffle=True,
    num_workers=config.training.num_workers,
    pin_memory=(
        config.training.pin_memory
        and device.type == "cuda"
    ),
)


# ==================================================
# 6. TabAKモデルの構築
# ==================================================

base_model = TabAKModel(
    vocab_size=tokenizer.actual_vocab_size,
    d_model=config.model.d_model,
    n_heads=config.model.n_heads,
    n_layers=config.model.n_layers,
    d_ff=config.model.d_ff,
    max_seq_len=config.model.max_seq_len,
    dropout=config.model.dropout,
    layer_norm_eps=config.model.layer_norm_eps,
    use_sdpa=config.model.use_sdpa,
)

model = TabAKLanguageModel(
    model=base_model,
    tie_word_embeddings=config.model.tie_word_embeddings,
)

model.to(device)


# ==================================================
# 7. 損失関数とOptimizer
# ==================================================

loss_fn = LanguageModelLoss()

optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=config.training.learning_rate,
    betas=config.training.betas,
    eps=config.training.eps,
    weight_decay=config.training.weight_decay,
)


# ==================================================
# 8. Trainer
# ==================================================

trainer = Trainer(
    model=model,
    loss_fn=loss_fn,
    optimizer=optimizer,
    device=device,
    task="language_model",
    gradient_accumulation_steps=(
        config.training.gradient_accumulation_steps
    ),
    max_grad_norm=config.training.max_grad_norm,
    use_amp=(
        config.training.mixed_precision == "fp16"
        and device.type == "cuda"
    ),
)


# ==================================================
# 9. 学習
# ==================================================

history = trainer.fit(
    train_loader=dataloader,
    epochs=config.training.num_epochs,
)

print("\nTraining completed.")
print(history)


# ==================================================
# 10. モデルとTokenizerの保存
# ==================================================

checkpoint_dir = Path("checkpoints")
checkpoint_dir.mkdir(parents=True, exist_ok=True)

save_checkpoint(
    path=checkpoint_dir / "tabak_language_model.pt",
    model=model,
    optimizer=optimizer,
    epoch=config.training.num_epochs,
    metrics=history,
    config=config,
)

tokenizer.save(
    checkpoint_dir / "tabak_language_tokenizer"
)

print("Model and tokenizer saved.")

