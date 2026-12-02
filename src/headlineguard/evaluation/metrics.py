"""Pure-Python metrics for classification evaluation."""

from collections import Counter
from collections.abc import Sequence


def classification_metrics(
    expected: Sequence[str],
    predicted: Sequence[str],
    labels: Sequence[str] | None = None,
) -> dict:
    """Calculate accuracy, per-label scores, and a confusion matrix.

    ``expected`` contains the reference labels and ``predicted`` contains
    the classifier outputs in the same order. Supplying ``labels`` keeps
    classes with no examples visible in the result. Scores with a zero
    denominator are reported as 0.0.
    """

    expected = list(expected)
    predicted = list(predicted)

    if len(expected) != len(predicted):
        raise ValueError(
            "expected and predicted must have the same number of labels"
        )

    if labels is None:
        metric_labels = sorted(set(expected) | set(predicted))
    else:
        metric_labels = list(labels)
        if len(metric_labels) != len(set(metric_labels)):
            raise ValueError("labels must not contain duplicates")

        unexpected = (set(expected) | set(predicted)) - set(metric_labels)
        if unexpected:
            raise ValueError(
                "labels is missing observed classes: "
                + ", ".join(sorted(unexpected))
            )

    expected_counts = Counter(expected)
    predicted_counts = Counter(predicted)
    true_positives = Counter(
        actual
        for actual, guess in zip(expected, predicted)
        if actual == guess
    )

    confusion_matrix = {
        actual: {
            guess: sum(
                1
                for expected_label, predicted_label
                in zip(expected, predicted)
                if expected_label == actual
                and predicted_label == guess
            )
            for guess in metric_labels
        }
        for actual in metric_labels
    }

    per_label = {}
    for label in metric_labels:
        support = expected_counts[label]
        predicted_count = predicted_counts[label]
        true_positive_count = true_positives[label]

        precision = (
            true_positive_count / predicted_count
            if predicted_count
            else 0.0
        )
        recall = (
            true_positive_count / support
            if support
            else 0.0
        )
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall
            else 0.0
        )

        per_label[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
            "support": support,
        }

    total = len(expected)
    correct = sum(
        actual == guess
        for actual, guess in zip(expected, predicted)
    )

    return {
        "accuracy": correct / total if total else 0.0,
        "total": total,
        "per_label": per_label,
        "confusion_matrix": confusion_matrix,
    }
