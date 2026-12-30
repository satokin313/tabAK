"""
TabAK: CSV対応テキスト分類モデルの学習

CSVから文章とラベルを読み込み、
学習用・検証用・テスト用データに分割して分類モデルを学習する。

Tokenizerは学習用データだけで学習する。

データ分割:
    Training   : モデルの学習
    Validation : 学習中の性能確認
    Test       : 学習終了後の最終評価
"""

import argparse
import json
import random
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader

from tabak import (
    TabAKConfig,
    TabAKModel,
    TabAKClassifier,
    TabAKTokenizer,
    ClassificationLoss,
    Trainer,
    save_checkpoint,
    set_seed,
    get_device,
)


# ==================================================
# 1. CSVデータの読み込み
# ==================================================

def load_csv_data(csv_path, text_column, label_column):

    csv_path = Path(csv_path)

    if not csv_path.is_file():
        raise FileNotFoundError(
            f"CSVファイルがありません: {csv_path}"
        )

    df = pd.read_csv(csv_path)

    if text_column not in df.columns:
        raise ValueError(
            f"文章列がありません: {text_column}"
        )

    if label_column not in df.columns:
        raise ValueError(
            f"ラベル列がありません: {label_column}"
        )

    df = df[[text_column, label_column]].dropna()

    texts = df[text_column].astype(str).tolist()
    labels = df[label_column].astype(str).tolist()

    valid = [
        (text.strip(), label.strip())
        for text, label in zip(texts, labels)
        if text.strip() and label.strip()
    ]

    if len(valid) == 0:
        raise ValueError(
            "有効なデータがありません。"
        )

    texts, labels = zip(*valid)

    return list(texts), list(labels)


# ==================================================
# 2. 層化データ分割
# ==================================================

def stratified_split(
    texts,
    labels,
    validation_size,
    test_size,
    seed,
):
    """
    クラスごとの割合を保ちながら、
    学習・検証・テストに分割する。
    """

    if validation_size <= 0 or validation_size >= 1:
        raise ValueError(
            "validation_size は0より大きく1未満にしてください。"
        )

    if test_size <= 0 or test_size >= 1:
        raise ValueError(
            "test_size は0より大きく1未満にしてください。"
        )

    if validation_size + test_size >= 1:
        raise ValueError(
            "validation_size と test_size の合計は1未満にしてください。"
        )

    label_indices = {}

    for index, label in enumerate(labels):
        label_indices.setdefault(label, []).append(index)

    rng = random.Random(seed)

    train_indices = []
    val_indices = []
    test_indices = []

    for label, indices in label_indices.items():

        if len(indices) < 3:
            raise ValueError(
                f"ラベル '{label}' のデータが3件未満です。"
                "学習・検証・テストにそれぞれ最低1件必要です。"
            )

        indices = indices.copy()
        rng.shuffle(indices)

        test_count = max(
            1,
            round(len(indices) * test_size),
        )

        val_count = max(
            1,
            round(len(indices) * validation_size),
        )

        # 学習データを最低1件確保する
        while test_count + val_count >= len(indices):

            if val_count >= test_count and val_count > 1:
                val_count -= 1

            elif test_count > 1:
                test_count -= 1

            else:
                raise ValueError(
                    f"ラベル '{label}' のデータを"
                    "3分割できません。"
                )

        test_indices.extend(
            indices[:test_count]
        )

        val_indices.extend(
            indices[
                test_count:test_count + val_count
            ]
        )

        train_indices.extend(
            indices[test_count + val_count:]
        )

    rng.shuffle(train_indices)
    rng.shuffle(val_indices)
    rng.shuffle(test_indices)

    train_texts = [texts[i] for i in train_indices]
    train_labels = [labels[i] for i in train_indices]

    val_texts = [texts[i] for i in val_indices]
    val_labels = [labels[i] for i in val_indices]

    test_texts = [texts[i] for i in test_indices]
    test_labels = [labels[i] for i in test_indices]

    return (
        train_texts,
        train_labels,
        val_texts,
        val_labels,
        test_texts,
        test_labels,
    )


# ==================================================
# 3. データ分割結果の表示
# ==================================================

def print_split_distribution(
    label_names,
    train_labels,
    val_labels,
    test_labels,
):
    """
    各データセットのクラス別件数と割合を表示する。
    """

    datasets = {
        "Training": train_labels,
        "Validation": val_labels,
        "Test": test_labels,
    }

    print("\nData split distribution:")

    header = (
        f"{'Class':<15}"
        f"{'Training':>15}"
        f"{'Validation':>15}"
        f"{'Test':>15}"
    )

    print(header)
    print("-" * len(header))

    for class_id, class_name in enumerate(label_names):

        row = f"{class_name:<15}"

        for dataset_labels in datasets.values():

            total = len(dataset_labels)
            count = dataset_labels.count(class_id)

            percentage = (
                count / total * 100
                if total > 0
                else 0.0
            )

            value = f"{count} ({percentage:.1f}%)"
            row += f"{value:>15}"

        print(row)

    print("-" * len(header))

    total_row = f"{'Total':<15}"

    for dataset_labels in datasets.values():

        total = len(dataset_labels)
        value = f"{total} (100.0%)"

        total_row += f"{value:>15}"

    print(total_row)


# ==================================================
# 4. Dataset
# ==================================================

class TextClassificationDataset(Dataset):

    def __init__(
        self,
        texts,
        labels,
        tokenizer,
        max_length,
    ):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, index):

        encoded = self.tokenizer.encode(
            self.texts[index],
            add_eos=True,
            max_length=self.max_length,
            padding=True,
            return_attention_mask=True,
        )

        return {
            "input_ids": torch.tensor(
                encoded["input_ids"],
                dtype=torch.long,
            ),
            "attention_mask": torch.tensor(
                encoded["attention_mask"],
                dtype=torch.long,
            ),
            "labels": torch.tensor(
                self.labels[index],
                dtype=torch.long,
            ),
        }


# ==================================================
# 5. 評価指標
# ==================================================

@torch.no_grad()
def evaluate_classifier(
    model,
    dataloader,
    device,
    num_classes,
):
    """
    混同行列から分類評価指標を計算する。

    クラス別:
        Precision
        Recall
        F1-score
        Support

    全体:
        Accuracy
        Macro Precision
        Macro Recall
        Macro F1
    """

    model.eval()

    confusion = torch.zeros(
        num_classes,
        num_classes,
        dtype=torch.long,
    )

    for batch in dataloader:

        input_ids = batch["input_ids"].to(device)
        attention_mask = batch["attention_mask"].to(device)
        labels = batch["labels"].to(device)

        logits = model(
            input_ids,
            attention_mask=attention_mask,
        )

        predictions = logits.argmax(dim=-1)

        for true_label, predicted_label in zip(
            labels.cpu(),
            predictions.cpu(),
        ):
            confusion[
                int(true_label),
                int(predicted_label),
            ] += 1

    total = confusion.sum().item()

    if total == 0:
        raise ValueError(
            "評価データが空です。"
        )

    accuracy = (
        confusion.diag().sum().item() / total
    )

    class_metrics = []

    precisions = []
    recalls = []
    f1_scores = []

    for class_id in range(num_classes):

        tp = confusion[class_id, class_id].item()

        fp = (
            confusion[:, class_id].sum().item() - tp
        )

        fn = (
            confusion[class_id, :].sum().item() - tp
        )

        support = (
            confusion[class_id, :].sum().item()
        )

        precision = (
            tp / (tp + fp)
            if tp + fp
            else 0.0
        )

        recall = (
            tp / (tp + fn)
            if tp + fn
            else 0.0
        )

        if precision + recall:
            f1 = (
                2 * precision * recall
                / (precision + recall)
            )
        else:
            f1 = 0.0

        class_metrics.append({
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "support": support,
        })

        precisions.append(precision)
        recalls.append(recall)
        f1_scores.append(f1)

    return {
        "accuracy": accuracy,
        "macro_precision": (
            sum(precisions) / num_classes
        ),
        "macro_recall": (
            sum(recalls) / num_classes
        ),
        "macro_f1": (
            sum(f1_scores) / num_classes
        ),
        "class_metrics": class_metrics,
        "confusion_matrix": confusion.tolist(),
    }


# ==================================================
# 6. 評価結果の表示
# ==================================================

def print_metrics(title, metrics, label_names):

    print(f"\n{title}")

    print("\nOverall metrics:")

    print(f"accuracy: {metrics['accuracy']}")
    print(f"macro_precision: {metrics['macro_precision']}")
    print(f"macro_recall: {metrics['macro_recall']}")
    print(f"macro_f1: {metrics['macro_f1']}")

    print("\nPer-class metrics:")

    header = (
        f"{'Class':<15}"
        f"{'Precision':>12}"
        f"{'Recall':>12}"
        f"{'F1-score':>12}"
        f"{'Support':>12}"
    )

    print(header)
    print("-" * len(header))

    for class_name, class_metric in zip(
        label_names,
        metrics["class_metrics"],
    ):

        print(
            f"{class_name:<15}"
            f"{class_metric['precision']:>12.4f}"
            f"{class_metric['recall']:>12.4f}"
            f"{class_metric['f1_score']:>12.4f}"
            f"{class_metric['support']:>12}"
        )

    print("\nConfusion matrix:")
    print(metrics["confusion_matrix"])


# ==================================================
# 7. メイン処理
# ==================================================

def main():

    parser = argparse.ArgumentParser(
        description="TabAK CSV text classification training"
    )

    parser.add_argument(
        "--csv",
        required=True,
        help="学習データCSV",
    )

    parser.add_argument(
        "--text-column",
        required=True,
        help="文章が格納されている列名",
    )

    parser.add_argument(
        "--label-column",
        required=True,
        help="分類ラベルが格納されている列名",
    )

    parser.add_argument(
        "--validation-size",
        type=float,
        default=0.2,
        help="検証データの割合",
    )

    parser.add_argument(
        "--test-size",
        type=float,
        default=0.1,
        help="テストデータの割合",
    )

    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
    )

    args = parser.parse_args()

    if not 0 < args.validation_size < 1:
        raise ValueError(
            "--validation-size は0より大きく1未満にしてください。"
        )

    if not 0 < args.test_size < 1:
        raise ValueError(
            "--test-size は0より大きく1未満にしてください。"
        )

    if args.validation_size + args.test_size >= 1:
        raise ValueError(
            "validation-size と test-size の合計は1未満にしてください。"
        )

    # --------------------------------------------------
    # 基本設定
    # --------------------------------------------------

    set_seed(42)

    config = TabAKConfig()
    device = get_device()

    epochs = (
        args.epochs
        if args.epochs is not None
        else config.training.num_epochs
    )

    batch_size = (
        args.batch_size
        if args.batch_size is not None
        else config.training.batch_size
    )

    if epochs <= 0 or batch_size <= 0:
        raise ValueError(
            "epochs と batch-size は1以上にしてください。"
        )

    print(f"Device: {device}")

    # --------------------------------------------------
    # CSV読み込み
    # --------------------------------------------------

    texts, raw_labels = load_csv_data(
        args.csv,
        args.text_column,
        args.label_column,
    )

    label_names = sorted(set(raw_labels))

    label_to_id = {
        label: index
        for index, label in enumerate(label_names)
    }

    labels = [
        label_to_id[label]
        for label in raw_labels
    ]

    num_classes = len(label_names)

    if num_classes < 2:
        raise ValueError(
            "分類には2種類以上のラベルが必要です。"
        )

    print(f"Total samples: {len(texts)}")
    print(f"Number of classes: {num_classes}")
    print(f"Labels: {label_to_id}")

    # --------------------------------------------------
    # 学習・検証・テストデータの分割
    # --------------------------------------------------

    (
        train_texts,
        train_labels,
        val_texts,
        val_labels,
        test_texts,
        test_labels,
    ) = stratified_split(
        texts,
        labels,
        args.validation_size,
        args.test_size,
        seed=42,
    )

    print(f"Training samples: {len(train_texts)}")
    print(f"Validation samples: {len(val_texts)}")
    print(f"Test samples: {len(test_texts)}")

    print_split_distribution(
        label_names,
        train_labels,
        val_labels,
        test_labels,
    )

    # --------------------------------------------------
    # Tokenizer
    # 学習用テキストだけで学習する
    # --------------------------------------------------

    tokenizer = TabAKTokenizer.from_config(
        config.tokenizer
    )

    tokenizer.train(
        train_texts,
        show_progress=False,
    )

    print(
        f"Vocabulary size: {tokenizer.actual_vocab_size}"
    )

    # --------------------------------------------------
    # Dataset
    # --------------------------------------------------

    train_dataset = TextClassificationDataset(
        train_texts,
        train_labels,
        tokenizer,
        config.model.max_seq_len,
    )

    val_dataset = TextClassificationDataset(
        val_texts,
        val_labels,
        tokenizer,
        config.model.max_seq_len,
    )

    test_dataset = TextClassificationDataset(
        test_texts,
        test_labels,
        tokenizer,
        config.model.max_seq_len,
    )

    # --------------------------------------------------
    # DataLoader
    # --------------------------------------------------

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=config.training.num_workers,
        pin_memory=(
            config.training.pin_memory
            and device.type == "cuda"
        ),
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config.training.num_workers,
        pin_memory=(
            config.training.pin_memory
            and device.type == "cuda"
        ),
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=config.training.num_workers,
        pin_memory=(
            config.training.pin_memory
            and device.type == "cuda"
        ),
    )

    # --------------------------------------------------
    # TabAKモデル
    # --------------------------------------------------

    model = TabAKModel(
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

    classifier = TabAKClassifier(
        model=model,
        num_classes=num_classes,
        pooling=config.classifier.pooling,
        dropout=config.classifier.dropout,
        eos_token_id=tokenizer.eos_token_id,
    )

    classifier.to(device)

    # --------------------------------------------------
    # Loss / Optimizer
    # --------------------------------------------------

    loss_fn = ClassificationLoss()

    optimizer = torch.optim.AdamW(
        classifier.parameters(),
        lr=config.training.learning_rate,
        betas=config.training.betas,
        eps=config.training.eps,
        weight_decay=config.training.weight_decay,
    )

    # --------------------------------------------------
    # Trainer
    # --------------------------------------------------

    trainer = Trainer(
        model=classifier,
        loss_fn=loss_fn,
        optimizer=optimizer,
        device=device,
        task="classification",
        gradient_accumulation_steps=(
            config.training.gradient_accumulation_steps
        ),
        max_grad_norm=config.training.max_grad_norm,
        use_amp=(
            config.training.mixed_precision == "fp16"
            and device.type == "cuda"
        ),
    )

    # --------------------------------------------------
    # 学習
    # --------------------------------------------------

    history = trainer.fit(
        train_loader=train_loader,
        val_loader=val_loader,
        epochs=epochs,
    )

    print("\nTraining completed.")
    print(history)

    # --------------------------------------------------
    # 検証データで評価
    # --------------------------------------------------

    val_metrics = evaluate_classifier(
        classifier,
        val_loader,
        device,
        num_classes,
    )

    print_metrics(
        "Validation metrics:",
        val_metrics,
        label_names,
    )

    # --------------------------------------------------
    # テストデータで最終評価
    # --------------------------------------------------

    test_metrics = evaluate_classifier(
        classifier,
        test_loader,
        device,
        num_classes,
    )

    print_metrics(
        "Test metrics:",
        test_metrics,
        label_names,
    )

    # --------------------------------------------------
    # モデル・Tokenizer・ラベル情報の保存
    # --------------------------------------------------

    checkpoint_dir = Path("checkpoints")
    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    config.classifier.num_classes = num_classes

    save_checkpoint(
        path=checkpoint_dir / "tabak_classifier.pt",
        model=classifier,
        optimizer=optimizer,
        epoch=epochs,
        metrics={
            "history": history,
            "validation": val_metrics,
            "test": test_metrics,
        },
        config=config,
    )

    tokenizer.save(
        checkpoint_dir / "tabak_tokenizer"
    )

    with open(
        checkpoint_dir / "tabak_label_mapping.json",
        "w",
        encoding="utf-8",
    ) as file:

        json.dump(
            {
                "label_to_id": label_to_id,
                "id_to_label": label_names,
            },
            file,
            ensure_ascii=False,
            indent=2,
        )

    print(
        "\nModel, tokenizer, and label mapping saved."
    )


if __name__ == "__main__":
    main()
