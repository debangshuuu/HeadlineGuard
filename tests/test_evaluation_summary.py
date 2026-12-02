import pytest

from headlineguard.evaluation.metrics import classification_metrics
from headlineguard.evaluation.summary import (
    render_summary_markdown,
    summarize_evaluation,
    write_summary_markdown,
)


def make_report(agent_predictions=None):
    expected = ["positive", "negative", "mixed"]
    baseline_predictions = ["positive", "negative", "unclear"]
    agent_predictions = agent_predictions or ["positive", "mixed", "mixed"]
    return {
        "schema_version": 1,
        "dataset": "data/golden_set.csv",
        "sentiment_target": "headline_tone",
        "example_count": len(expected),
        "agent_prediction_errors": 1,
        "metrics": {
            "keyword_baseline": classification_metrics(
                expected, baseline_predictions,
                labels=["positive", "negative", "mixed", "neutral", "unclear"],
            ),
            "agent": classification_metrics(
                expected, agent_predictions,
                labels=["positive", "negative", "mixed", "neutral", "unclear"],
            ),
        },
    }


def test_summary_compares_accuracy_and_per_sentiment_f1():
    summary = summarize_evaluation(make_report())

    assert summary["example_count"] == 3
    assert summary["agent_prediction_errors"] == 1
    assert summary["accuracy"] == {
        "keyword_baseline": pytest.approx(2 / 3),
        "agent": pytest.approx(2 / 3),
        "agent_delta": pytest.approx(0.0),
        "winner": "tie",
    }
    assert summary["per_label"]["mixed"]["support"] == 1
    assert summary["per_label"]["mixed"]["agent_f1"] == pytest.approx(2 / 3)
    assert summary["per_label"]["mixed"]["keyword_baseline_f1"] == 0.0


def test_summary_identifies_agent_or_baseline_accuracy_winner():
    agent_wins = summarize_evaluation(
        make_report(["positive", "negative", "mixed"])
    )
    baseline_wins = summarize_evaluation(
        make_report(["unclear", "mixed", "positive"])
    )

    assert agent_wins["accuracy"]["winner"] == "agent"
    assert baseline_wins["accuracy"]["winner"] == "keyword_baseline"


def test_markdown_summary_includes_comparison_and_scope():
    summary = summarize_evaluation(make_report())

    markdown = render_summary_markdown(summary)

    assert "Keyword baseline accuracy: 66.7%" in markdown
    assert "Agent accuracy: 66.7%" in markdown
    assert "Accuracy tied" in markdown
    assert "| mixed | 1 |" in markdown
    assert "does not evaluate company verification" in markdown


def test_writer_creates_parent_directory_and_markdown_file(tmp_path):
    destination = tmp_path / "results" / "summary.md"

    summary = write_summary_markdown(make_report(), destination)

    assert destination.exists()
    assert destination.read_text(encoding="utf-8").startswith(
        "# Sentiment Evaluation Summary"
    )
    assert summary["dataset"] == "data/golden_set.csv"


@pytest.mark.parametrize(
    "change, message",
    [
        ({"schema_version": 2}, "unsupported evaluation report"),
        ({"metrics": None}, "missing metrics"),
        ({"example_count": 0}, "positive integer"),
    ],
)
def test_summary_rejects_malformed_report(change, message):
    report = make_report()
    report.update(change)

    with pytest.raises(ValueError, match=message):
        summarize_evaluation(report)
