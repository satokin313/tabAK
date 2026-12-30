"""
TabAK: 学習済みテキスト分類モデルによる推論

保存済みのモデル、Tokenizer、ラベル対応表を読み込み、
単一文章またはCSV内の複数文章を分類する。

CSV入力の場合:
    元のCSV列を保持し、
    予測ラベル・クラスID・各クラスの確率を追加して保存する。
"""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from tabak import (
    TabAKModel,
    TabAKClassifier,
    TabAKTokenizer,
    load_checkpoint,
    get_device,
)


# ==================================================
# 1. 保存先とデバイス
# ==================================================

PROJECT_DIR = Path(__file__).resolve().parent.parent

CHECKPOINT_PATH = (
    PROJECT_DIR / "checkpoints" / "tabak_classifier.pt"
)

TOKENIZER_PATH = (
    PROJECT_DIR / "checkpoints" / "tabak_tokenizer"
)

LABEL_MAPPING_PATH = (
    PROJECT_DIR / "checkpoints" / "tabak_label_mapping.json"
)


# ==================================================
# 2. 学習済みモデルの読み込み
# ==================================================

def load_trained_classifier():

    device = get_device()

    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(
            f"Checkpointがありません: {CHECKPOINT_PATH}"
        )

    if not TOKENIZER_PATH.is_dir():
        raise FileNotFoundError(
            f"Tokenizerがありません: {TOKENIZER_PATH}"
        )

    if not LABEL_MAPPING_PATH.is_file():
        raise FileNotFoundError(
            f"ラベル対応表がありません: {LABEL_MAPPING_PATH}"
        )

    # 保存済みTokenizerを読み込む
    tokenizer = TabAKTokenizer.load(
        TOKENIZER_PATH
    )

    # ラベル対応表を読み込む
    with open(
        LABEL_MAPPING_PATH,
        "r",
        encoding="utf-8",
    ) as f:
        label_mapping = json.load(f)

    if "id_to_label" not in label_mapping:
        raise ValueError(
            "ラベル対応表にid_to_labelがありません。"
        )

    id_to_label = {
        class_id: label
        for class_id, label in enumerate(
            label_mapping["id_to_label"]
        )
    }

    # Checkpointから学習時の設定を取得
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location="cpu",
        weights_only=True,
    )

    saved_config = checkpoint.get("config")

    if not isinstance(saved_config, dict):
        raise ValueError(
            "Checkpointにモデル設定が保存されていません。"
        )

    model_config = saved_config.get("model")
    classifier_config = saved_config.get("classifier")

    if not isinstance(model_config, dict):
        raise ValueError(
            "CheckpointにModelConfigがありません。"
        )

    if not isinstance(classifier_config, dict):
        raise ValueError(
            "CheckpointにClassifierConfigがありません。"
        )

    # 学習時と同じTransformerを構築
    model = TabAKModel(
        vocab_size=tokenizer.actual_vocab_size,
        d_model=model_config["d_model"],
        n_heads=model_config["n_heads"],
        n_layers=model_config["n_layers"],
        d_ff=model_config["d_ff"],
        max_seq_len=model_config["max_seq_len"],
        dropout=model_config["dropout"],
        layer_norm_eps=model_config["layer_norm_eps"],
        use_sdpa=model_config["use_sdpa"],
    )

    # 学習時と同じ分類Headを構築
    classifier = TabAKClassifier(
        model=model,
        num_classes=classifier_config["num_classes"],
        pooling=classifier_config["pooling"],
        dropout=classifier_config["dropout"],
        eos_token_id=tokenizer.eos_token_id,
    )

    if len(id_to_label) != classifier_config["num_classes"]:
        raise ValueError(
            "ラベル数とモデルの分類クラス数が一致しません。"
        )

    # 保存済みの学習済み重みを復元
    load_checkpoint(
        path=CHECKPOINT_PATH,
        model=classifier,
        map_location=device,
    )

    classifier.to(device)
    classifier.eval()

    return (
        classifier,
        tokenizer,
        model_config,
        id_to_label,
        device,
    )


# ==================================================
# 3. 文章の分類
# ==================================================

def predict(
    text,
    classifier,
    tokenizer,
    max_length,
    device,
):

    # 文章をTokenizerで変換
    encoded = tokenizer.encode(
        text,
        add_eos=True,
        max_length=max_length,
        padding=True,
        return_attention_mask=True,
    )

    input_ids = torch.tensor(
        encoded["input_ids"],
        dtype=torch.long,
    ).unsqueeze(0).to(device)

    attention_mask = torch.tensor(
        encoded["attention_mask"],
        dtype=torch.long,
    ).unsqueeze(0).to(device)

    # 分類
    with torch.inference_mode():

        logits = classifier(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

        probabilities = torch.softmax(
            logits,
            dim=-1,
        )

        predicted_class = probabilities.argmax(
            dim=-1
        ).item()

    return predicted_class, probabilities[0].cpu()


# ==================================================
# 4. CSVの一括予測
# ==================================================

def predict_csv(
    input_csv,
    output_csv,
    text_column,
    classifier,
    tokenizer,
    max_length,
    id_to_label,
    device,
):
    """
    CSV内の文章を分類し、予測結果を追加して保存する。
    """

    input_csv = Path(input_csv)
    output_csv = Path(output_csv)

    if not input_csv.is_file():
        raise FileNotFoundError(
            f"入力CSVがありません: {input_csv}"
        )

    df = pd.read_csv(input_csv)

    if text_column not in df.columns:
        raise ValueError(
            f"指定された文章列がありません: {text_column}"
        )

    if len(df) == 0:
        raise ValueError(
            "入力CSVにデータがありません。"
        )

    predicted_ids = []
    predicted_labels = []
    all_probabilities = []

    print(f"Input CSV: {input_csv}")
    print(f"Total samples: {len(df)}")

    # CSVの各文章を分類
    for index, value in enumerate(df[text_column]):

        text = "" if pd.isna(value) else str(value)

        predicted_class, probabilities = predict(
            text=text,
            classifier=classifier,
            tokenizer=tokenizer,
            max_length=max_length,
            device=device,
        )

        predicted_label = id_to_label[predicted_class]

        predicted_ids.append(predicted_class)
        predicted_labels.append(predicted_label)

        all_probabilities.append(
            probabilities.tolist()
        )

        if (index + 1) % 100 == 0:
            print(
                f"Processed: {index + 1}/{len(df)}"
            )

    # 予測結果を元のDataFrameに追加
    df["predicted_label"] = predicted_labels
    df["predicted_id"] = predicted_ids

    # クラスごとの確率列を追加
    for class_id, label in id_to_label.items():

        column_name = f"probability_{label}"

        df[column_name] = [
            probabilities[class_id]
            for probabilities in all_probabilities
        ]

    # 出力先ディレクトリを作成
    output_csv.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    df.to_csv(
        output_csv,
        index=False,
        encoding="utf-8-sig",
    )

    print("\nPrediction completed.")
    print(f"Output CSV: {output_csv}")
    print(f"Predicted samples: {len(df)}")


# ==================================================
# 5. 実行
# ==================================================

def main():

    parser = argparse.ArgumentParser(
        description="TabAK text classification"
    )

    parser.add_argument(
        "text",
        nargs="*",
        help="分類する文章（単一文章の推論用）",
    )

    parser.add_argument(
        "--input-csv",
        help="複数文章を含む入力CSV",
    )

    parser.add_argument(
        "--text-column",
        default="text",
        help="CSV内の文章列名（初期値: text）",
    )

    parser.add_argument(
        "--output-csv",
        default="predictions.csv",
        help="予測結果の保存先（初期値: predictions.csv）",
    )

    args = parser.parse_args()

    # 入力方法を確認
    if args.input_csv and args.text:
        parser.error(
            "文章の直接指定と--input-csvは同時に使用できません。"
        )

    if not args.input_csv and not args.text:
        parser.error(
            "文章または--input-csvを指定してください。"
        )

    # 学習済みモデルを読み込む
    (
        classifier,
        tokenizer,
        model_config,
        id_to_label,
        device,
    ) = load_trained_classifier()

    print(f"Device: {device}")

    # --------------------------------------------------
    # CSV入力の場合
    # --------------------------------------------------

    if args.input_csv:

        predict_csv(
            input_csv=args.input_csv,
            output_csv=args.output_csv,
            text_column=args.text_column,
            classifier=classifier,
            tokenizer=tokenizer,
            max_length=model_config["max_seq_len"],
            id_to_label=id_to_label,
            device=device,
        )

    # --------------------------------------------------
    # 単一文章入力の場合
    # --------------------------------------------------

    else:

        text = " ".join(args.text)

        predicted_class, probabilities = predict(
            text=text,
            classifier=classifier,
            tokenizer=tokenizer,
            max_length=model_config["max_seq_len"],
            device=device,
        )

        predicted_label = id_to_label.get(
            predicted_class,
            f"Unknown class ({predicted_class})",
        )

        print(f"Input: {text}")

        print(
            f"Predicted class: {predicted_label} "
            f"(ID: {predicted_class})"
        )

        print("Class probabilities:")

        for class_id, probability in enumerate(probabilities):

            label = id_to_label.get(
                class_id,
                f"Unknown class ({class_id})",
            )

            print(
                f"  {label}: {probability.item():.4f}"
            )


if __name__ == "__main__":
    main()
