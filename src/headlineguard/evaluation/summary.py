"""Summarize and compare sentiment evaluation reports."""

from collections.abc import Mapping
from pathlib import Path
from typing import Any


def summarize_evaluation(report: Mapping[str, Any]) -> dict[str, Any]:
    """Build baseline-versus-agent comparisons from a runner report.

    This accepts the JSON-compatible report returned by the evaluation
    runner and does not run any models or perform network requests.
    """

    if report.get("schema_version") != 1:
        raise ValueError("unsupported evaluation report schema_version")

    metrics = report.get("metrics")
    if not isinstance(metrics, Mapping):
        raise ValueError("evaluation report is missing metrics")
    baseline = metrics.get("keyword_baseline")
    agent = metrics.get("agent")
    if not isinstance(baseline, Mapping) or not isinstance(agent, Mapping):
        raise ValueError("evaluation report must include baseline and agent metrics")

    example_count = report.get("example_count")
    if not isinstance(example_count, int) or isinstance(example_count, bool) or example_count < 1:
        raise ValueError("example_count must be a positive integer")

    baseline_accuracy = _accuracy(baseline, "keyword_baseline")
    agent_accuracy = _accuracy(agent, "agent")
    if baseline.get("total") != example_count or agent.get("total") != example_count:
        raise ValueError("metric totals must match example_count")

    baseline_per_label = baseline.get("per_label")
    agent_per_label = agent.get("per_label")
    if not isinstance(baseline_per_label, Mapping) or not isinstance(agent_per_label, Mapping):
        raise ValueError("per-label metrics are missing")

    baseline_labels = set(baseline_per_label)
    agent_labels = set(agent_per_label)
    agent_only_labels = agent_labels - baseline_labels
    baseline_only_labels = baseline_labels - agent_labels

    if baseline_only_labels or agent_only_labels - {"error"}:
        raise ValueError("baseline and agent must report the same sentiment labels")

    # The runner adds this prediction-only bucket to the agent metrics. It is
    # not a sentiment class, so validate it and report its count separately.
    if "error" in agent_only_labels:
        error_metrics = agent_per_label["error"]
        if not isinstance(error_metrics, Mapping):
            raise ValueError("invalid agent error-bucket metrics")
        error_support = error_metrics.get("support")
        if not isinstance(error_support, int) or isinstance(error_support, bool) or error_support != 0:
            raise ValueError("agent error bucket must have zero support")

    label_comparisons: dict[str, dict[str, float | int]] = {}
    for label in baseline_per_label:
        baseline_scores = baseline_per_label[label]
        agent_scores = agent_per_label[label]
        if not isinstance(baseline_scores, Mapping) or not isinstance(agent_scores, Mapping):
            raise ValueError(f"invalid per-label metrics for {label!r}")
        baseline_f1 = _score(baseline_scores, "f1", f"keyword_baseline/{label}")
        agent_f1 = _score(agent_scores, "f1", f"agent/{label}")
        baseline_support = baseline_scores.get("support")
        agent_support = agent_scores.get("support")
        if baseline_support != agent_support:
            raise ValueError(f"support differs between classifiers for {label!r}")
        if not isinstance(baseline_support, int) or baseline_support < 0:
            raise ValueError(f"invalid support for {label!r}")

        label_comparisons[label] = {
            "support": baseline_support,
            "keyword_baseline_f1": baseline_f1,
            "agent_f1": agent_f1,
            "agent_f1_delta": agent_f1 - baseline_f1,
        }

    accuracy_delta = agent_accuracy - baseline_accuracy
    if accuracy_delta > 0:
        accuracy_winner = "agent"
    elif accuracy_delta < 0:
        accuracy_winner = "keyword_baseline"
    else:
        accuracy_winner = "tie"

    prediction_errors = report.get("agent_prediction_errors", 0)
    if not isinstance(prediction_errors, int) or isinstance(prediction_errors, bool) or prediction_errors < 0:
        raise ValueError("agent_prediction_errors must be a non-negative integer")

    return {
        "schema_version": 1,
        "dataset": str(report.get("dataset", "")),
        "sentiment_target": str(report.get("sentiment_target", "headline_tone")),
        "example_count": example_count,
        "agent_prediction_errors": prediction_errors,
        "accuracy": {
            "keyword_baseline": baseline_accuracy,
            "agent": agent_accuracy,
            "agent_delta": accuracy_delta,
            "winner": accuracy_winner,
        },
        "per_label": label_comparisons,
    }


def render_summary_markdown(summary: Mapping[str, Any]) -> str:
    """Render a compact, human-readable sentiment comparison."""

    accuracy = summary["accuracy"]
    delta_points = accuracy["agent_delta"] * 100
    if delta_points > 0:
        direction = f"Agent higher by {delta_points:.1f} percentage points"
    elif delta_points < 0:
        direction = f"Keyword baseline higher by {abs(delta_points):.1f} percentage points"
    else:
        direction = "Accuracy tied"

    dataset = summary.get("dataset") or "unspecified dataset"
    lines = [
        "# Sentiment Evaluation Summary",
        "",
        f"- Dataset: `{dataset}`",
        f"- Sentiment target: {summary['sentiment_target']}",
        f"- Examples: {summary['example_count']}",
        f"- Agent prediction errors: {summary['agent_prediction_errors']}",
        f"- Keyword baseline accuracy: {accuracy['keyword_baseline']:.1%}",
        f"- Agent accuracy: {accuracy['agent']:.1%}",
        f"- Accuracy comparison: {direction}",
        "",
        "| Sentiment | Support | Baseline F1 | Agent F1 | Agent minus baseline |",
        "|---|---:|---:|---:|---:|",
    ]

    for label, values in summary["per_label"].items():
        lines.append(
            f"| {label} | {values['support']} | "
            f"{values['keyword_baseline_f1']:.3f} | {values['agent_f1']:.3f} | "
            f"{values['agent_f1_delta']:+.3f} |"
        )

    lines.append("")
    lines.append("This report measures sentiment classification only; it does not evaluate company verification or trading outcomes.")
    return "\n".join(lines) + "\n"


def write_summary_markdown(
    report: Mapping[str, Any],
    output_path: str | Path,
) -> dict[str, Any]:
    """Summarize a report and save the rendered Markdown."""

    summary = summarize_evaluation(report)
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(render_summary_markdown(summary), encoding="utf-8")
    return summary


def _accuracy(metrics: Mapping[str, Any], classifier: str) -> float:
    accuracy = _score(metrics, "accuracy", classifier)
    if accuracy > 1:
        raise ValueError(f"accuracy for {classifier} must be between 0 and 1")
    return accuracy


def _score(metrics: Mapping[str, Any], key: str, classifier: str) -> float:
    score = metrics.get(key)
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        raise ValueError(f"{key} for {classifier} must be numeric")
    if not 0 <= score <= 1:
        raise ValueError(f"{key} for {classifier} must be between 0 and 1")
    return float(score)
