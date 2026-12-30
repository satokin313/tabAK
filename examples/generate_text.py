
"""
TabAK: 文章生成サンプル

学習済みの言語モデルとTokenizerを読み込み、
入力文章の続きを生成する。
"""

from pathlib import Path

import torch

from tabak import (
    TabAKConfig,
    TabAKModel,
    TabAKLanguageModel,
    TabAKTokenizer,
    TextGenerator,
    load_checkpoint,
    get_device,
    count_parameters,
)


# ==================================================
# 1. 基本設定
# ==================================================

config = TabAKConfig()

device = get_device(config.training.device)

checkpoint_path = Path(
    "checkpoints/tabak_language_model.pt"
)

tokenizer_dir = Path(
    "checkpoints/tabak_language_tokenizer"
)

print(f"Device: {device}")


# ==================================================
# 2. 保存ファイルの確認
# ==================================================

if not checkpoint_path.is_file():
    raise FileNotFoundError(
        f"チェックポイントが見つかりません: {checkpoint_path}\n"
        "先にtrain_language_model.pyを実行してください。"
    )

if not tokenizer_dir.is_dir():
    raise FileNotFoundError(
        f"Tokenizerディレクトリが見つかりません: {tokenizer_dir}\n"
        "先にtrain_language_model.pyを実行してください。"
    )


# ==================================================
# 3. Tokenizerの読み込み
# ==================================================

tokenizer = TabAKTokenizer.load(tokenizer_dir)

vocab_size = tokenizer.actual_vocab_size

print(f"Vocabulary size: {vocab_size}")


# ==================================================
# 4. モデルの構築
# ==================================================

model = TabAKModel(
    vocab_size=vocab_size,
    d_model=config.model.d_model,
    n_heads=config.model.n_heads,
    n_layers=config.model.n_layers,
    d_ff=config.model.d_ff,
    max_seq_len=config.model.max_seq_len,
    dropout=config.model.dropout,
    layer_norm_eps=config.model.layer_norm_eps,
    use_sdpa=config.model.use_sdpa,
)

language_model = TabAKLanguageModel(
    model=model,
    tie_word_embeddings=config.model.tie_word_embeddings,
)


# ==================================================
# 5. チェックポイントの読み込み
# ==================================================

checkpoint = load_checkpoint(
    path=checkpoint_path,
    model=language_model,
    map_location=device,
)

language_model.to(device)
language_model.eval()

print("Checkpoint loaded.")
print(
    f"Parameters: {count_parameters(language_model):,}"
)


# ==================================================
# 6. 文章生成器の構築
# ==================================================

generator = TextGenerator(
    model=language_model,
    eos_token_id=tokenizer.eos_token_id,
    pad_token_id=tokenizer.pad_token_id,
    bos_token_id=tokenizer.bos_token_id,
)


# ==================================================
# 7. 生成設定
# ==================================================

generation_config = config.generation


# ==================================================
# 8. 入力文章
# ==================================================

prompt = "機械学習とは"

input_ids = tokenizer.encode(
    prompt,
    add_bos=True,
    add_eos=False,
    max_length=config.model.max_seq_len,
)

input_ids = torch.tensor(
    [input_ids],
    dtype=torch.long,
    device=device,
)


# ==================================================
# 9. 文章生成
# ==================================================

with torch.no_grad():

    output_ids = generator.generate(
        input_ids=input_ids,
        max_new_tokens=generation_config.max_new_tokens,
        temperature=generation_config.temperature,
        top_k=generation_config.top_k,
        top_p=generation_config.top_p,
        repetition_penalty=(
            generation_config.repetition_penalty
        ),
        do_sample=generation_config.do_sample,
        use_cache=generation_config.use_cache,
    )


# ==================================================
# 10. 結果の表示
# ==================================================

generated_text = tokenizer.decode(
    output_ids[0].tolist(),
    skip_special_tokens=True,
)

print("\n" + "=" * 50)
print("Input:")
print(prompt)

print("\nGenerated text:")
print(generated_text)
print("=" * 50)

