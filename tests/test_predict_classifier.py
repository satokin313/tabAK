import pandas as pd
import pytest
import torch

from examples import predict_classifier


def test_predict_csv(tmp_path, monkeypatch):
    input_csv = tmp_path / "input.csv"
    output_csv = tmp_path / "output.csv"

    pd.DataFrame(
        {
            "text": [
                "良い商品です。",
                "普通の商品です。",
                "悪い商品です。",
            ],
            "other": [1, 2, 3],
        }
    ).to_csv(input_csv, index=False)

    predictions = [
        (2, torch.tensor([0.1, 0.2, 0.7])),
        (1, torch.tensor([0.2, 0.6, 0.2])),
        (0, torch.tensor([0.8, 0.1, 0.1])),
    ]

    call_count = {"value": 0}

    def fake_predict(text, classifier, tokenizer, max_length, device):
        result = predictions[call_count["value"]]
        call_count["value"] += 1
        return result

    monkeypatch.setattr(
        predict_classifier,
        "predict",
        fake_predict,
    )

    id_to_label = {
        0: "negative",
        1: "neutral",
        2: "positive",
    }

    predict_classifier.predict_csv(
        input_csv=input_csv,
        output_csv=output_csv,
        text_column="text",
        classifier=None,
        tokenizer=None,
        max_length=128,
        id_to_label=id_to_label,
        device=torch.device("cpu"),
    )

    result = pd.read_csv(output_csv)

    assert len(result) == 3
    assert "predicted_label" in result.columns
    assert "predicted_id" in result.columns

    assert result["predicted_label"].tolist() == [
        "positive",
        "neutral",
        "negative",
    ]

    assert result["predicted_id"].tolist() == [2, 1, 0]

    assert "probability_negative" in result.columns
    assert "probability_neutral" in result.columns
    assert "probability_positive" in result.columns

    assert result["probability_positive"].iloc[0] == pytest.approx(0.7)
    assert result["probability_neutral"].iloc[1] == pytest.approx(0.6)
    assert result["probability_negative"].iloc[2] == pytest.approx(0.8)

    assert call_count["value"] == 3


def test_predict_csv_missing_text_column(tmp_path):
    input_csv = tmp_path / "input.csv"
    output_csv = tmp_path / "output.csv"

    pd.DataFrame(
        {"message": ["テスト文章"]}
    ).to_csv(input_csv, index=False)

    with pytest.raises(ValueError):
        predict_classifier.predict_csv(
            input_csv=input_csv,
            output_csv=output_csv,
            text_column="text",
            classifier=None,
            tokenizer=None,
            max_length=128,
            id_to_label={0: "negative"},
            device=torch.device("cpu"),
        )


def test_predict_csv_empty_dataframe(tmp_path):
    input_csv = tmp_path / "empty.csv"
    output_csv = tmp_path / "output.csv"

    pd.DataFrame(
        {"text": []}
    ).to_csv(input_csv, index=False)

    with pytest.raises(ValueError):
        predict_classifier.predict_csv(
            input_csv=input_csv,
            output_csv=output_csv,
            text_column="text",
            classifier=None,
            tokenizer=None,
            max_length=128,
            id_to_label={0: "negative"},
            device=torch.device("cpu"),
        )
