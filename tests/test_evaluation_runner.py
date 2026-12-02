import csv
import json

import pytest

from headlineguard.evaluation.runner import load_evaluation_rows, run_evaluation


FIELDS = ["id", "headline", "summary", "expected_sentiment"]


def write_dataset(path, rows, fields=FIELDS):
    with path.open("w", newline="", encoding="utf-8") as dataset_file:
        writer = csv.DictWriter(dataset_file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def test_runner_compares_baseline_and_agent_and_writes_json(tmp_path):
    dataset = tmp_path / "examples.csv"
    report = tmp_path / "results" / "evaluation.json"
    write_dataset(
        dataset,
        [
            {
                "id": "A1",
                "headline": "Company reports strong growth",
                "summary": "",
                "expected_sentiment": "positive",
            },
            {
                "id": "A2",
                "headline": "Company cuts its outlook",
                "summary": "",
                "expected_sentiment": "negative",
            },
        ],
    )
    calls = []

    def agent(headline, summary):
        calls.append((headline, summary))
        return "positive" if "growth" in headline else "negative"

    result = run_evaluation(dataset, agent, report)

    assert result["example_count"] == 2
    assert result["sentiment_target"] == "headline_tone"
    assert result["metrics"]["keyword_baseline"]["accuracy"] == 1.0
    assert result["metrics"]["agent"]["accuracy"] == 1.0
    assert result["agent_prediction_errors"] == 0
    assert calls == [
        ("Company reports strong growth", None),
        ("Company cuts its outlook", None),
    ]
    assert json.loads(report.read_text(encoding="utf-8")) == result


def test_runner_counts_failed_agent_predictions_in_error_bucket(tmp_path):
    dataset = tmp_path / "examples.csv"
    write_dataset(
        dataset,
        [{
            "id": "A1",
            "headline": "Company reports strong growth",
            "summary": "",
            "expected_sentiment": "positive",
        }],
    )

    def failed_agent(_headline, _summary):
        raise RuntimeError("provider detail with possible secret")

    result = run_evaluation(dataset, failed_agent)

    assert result["agent_prediction_errors"] == 1
    assert result["predictions"][0]["agent"] == "error"
    assert result["predictions"][0]["agent_error"] == "RuntimeError"
    assert "possible secret" not in json.dumps(result)
    assert result["metrics"]["agent"]["confusion_matrix"]["positive"]["error"] == 1
    assert result["metrics"]["agent"]["accuracy"] == 0.0
    assert result["metrics"]["agent"]["total"] == 1


@pytest.mark.parametrize("predictor", [
    lambda _headline, _summary: None,
    lambda _headline, _summary: "unclear",
])
def test_unclear_gold_only_credits_a_genuine_unclear_prediction(
    tmp_path,
    predictor,
):
    dataset = tmp_path / "examples.csv"
    write_dataset(
        dataset,
        [{
            "id": "A1",
            "headline": "Markets remain volatile amid global uncertainty",
            "summary": "",
            "expected_sentiment": "unclear",
        }],
    )

    result = run_evaluation(dataset, predictor)

    metrics = result["metrics"]["agent"]
    assert metrics["total"] == 1
    if result["predictions"][0]["agent_error"]:
        assert result["predictions"][0]["agent"] == "error"
        assert metrics["accuracy"] == 0.0
        assert metrics["confusion_matrix"]["unclear"]["error"] == 1
    else:
        assert result["predictions"][0]["agent"] == "unclear"
        assert metrics["accuracy"] == 1.0
        assert metrics["confusion_matrix"]["unclear"]["unclear"] == 1


@pytest.mark.parametrize(
    "rows, message",
    [
        ([{"id": "", "headline": "x", "summary": "", "expected_sentiment": "positive"}], "blank id"),
        ([{"id": "A1", "headline": " ", "summary": "", "expected_sentiment": "positive"}], "blank headline"),
        ([{"id": "A1", "headline": "x", "summary": "", "expected_sentiment": "bad"}], "invalid expected_sentiment"),
    ],
)
def test_loader_rejects_invalid_rows(tmp_path, rows, message):
    dataset = tmp_path / "examples.csv"
    write_dataset(dataset, rows)

    with pytest.raises(ValueError, match=message):
        load_evaluation_rows(dataset)


def test_loader_rejects_duplicate_ids(tmp_path):
    dataset = tmp_path / "examples.csv"
    row = {
        "id": "A1",
        "headline": "A headline",
        "summary": "",
        "expected_sentiment": "neutral",
    }
    write_dataset(dataset, [row, row])

    with pytest.raises(ValueError, match="duplicate dataset id"):
        load_evaluation_rows(dataset)


def test_loader_rejects_missing_columns(tmp_path):
    dataset = tmp_path / "examples.csv"
    write_dataset(dataset, [{"id": "A1", "headline": "A headline"}], ["id", "headline"])

    with pytest.raises(ValueError, match="missing required columns"):
        load_evaluation_rows(dataset)


def test_runner_rejects_invalid_agent_label(tmp_path):
    dataset = tmp_path / "examples.csv"
    write_dataset(
        dataset,
        [{
            "id": "A1",
            "headline": "Company reports strong growth",
            "summary": "",
            "expected_sentiment": "positive",
        }],
    )

    with pytest.raises(ValueError, match="invalid sentiment"):
        run_evaluation(dataset, lambda _headline, _summary: "great")
