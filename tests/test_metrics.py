import pytest

from headlineguard.evaluation.metrics import classification_metrics


def test_calculates_accuracy_per_label_scores_and_confusion_matrix():
    result = classification_metrics(
        expected=["positive", "negative", "positive", "neutral"],
        predicted=["positive", "negative", "negative", "neutral"],
    )

    assert result["accuracy"] == 0.75
    assert result["total"] == 4
    assert result["per_label"]["positive"] == {
        "precision": 1.0,
        "recall": 0.5,
        "f1": pytest.approx(2 / 3),
        "support": 2,
    }
    assert result["per_label"]["negative"] == {
        "precision": 0.5,
        "recall": 1.0,
        "f1": pytest.approx(2 / 3),
        "support": 1,
    }
    assert result["confusion_matrix"]["positive"] == {
        "negative": 1,
        "neutral": 0,
        "positive": 1,
    }


def test_labels_include_classes_with_no_examples_or_predictions():
    result = classification_metrics(
        expected=["positive"],
        predicted=["negative"],
        labels=["positive", "negative", "unclear"],
    )

    assert result["per_label"]["positive"] == {
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "support": 1,
    }
    assert result["per_label"]["unclear"] == {
        "precision": 0.0,
        "recall": 0.0,
        "f1": 0.0,
        "support": 0,
    }
    assert result["confusion_matrix"]["unclear"] == {
        "positive": 0,
        "negative": 0,
        "unclear": 0,
    }


def test_empty_inputs_return_zero_accuracy():
    result = classification_metrics([], [], labels=["positive", "negative"])

    assert result["accuracy"] == 0.0
    assert result["total"] == 0
    assert result["per_label"]["positive"]["support"] == 0


def test_mismatched_input_lengths_raise_value_error():
    with pytest.raises(ValueError, match="same number"):
        classification_metrics(["positive"], [])


def test_duplicate_metric_labels_raise_value_error():
    with pytest.raises(ValueError, match="duplicates"):
        classification_metrics([], [], labels=["positive", "positive"])


def test_observed_classes_must_be_in_explicit_labels():
    with pytest.raises(ValueError, match="missing observed classes"):
        classification_metrics(
            ["positive"],
            ["negative"],
            labels=["positive"],
        )
