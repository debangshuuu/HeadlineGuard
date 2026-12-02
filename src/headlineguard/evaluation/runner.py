"""Run offline sentiment evaluation against a labeled CSV dataset."""

import csv
import json
from collections.abc import Callable
from pathlib import Path

from headlineguard.evaluation.baseline import keyword_baseline
from headlineguard.evaluation.metrics import classification_metrics
from headlineguard.models import Sentiment


SENTIMENT_LABELS: tuple[Sentiment, ...] = (
    "positive",
    "negative",
    "neutral",
    "mixed",
    "unclear",
)
_PREDICTION_ERROR_LABEL = "error"
_AGENT_METRIC_LABELS = SENTIMENT_LABELS + (_PREDICTION_ERROR_LABEL,)
_REQUIRED_COLUMNS = {"id", "headline", "summary", "expected_sentiment"}
AgentSentimentPredictor = Callable[[str, str | None], Sentiment | None]


def load_evaluation_rows(dataset_path: str | Path) -> list[dict[str, str]]:
    """Read and validate the columns needed for sentiment evaluation."""

    path = Path(dataset_path)
    try:
        with path.open("r", newline="", encoding="utf-8-sig") as dataset_file:
            reader = csv.DictReader(dataset_file)
            if reader.fieldnames is None:
                raise ValueError("dataset is missing a CSV header")

            missing_columns = _REQUIRED_COLUMNS - set(reader.fieldnames)
            if missing_columns:
                raise ValueError(
                    "dataset is missing required columns: "
                    + ", ".join(sorted(missing_columns))
                )

            rows = list(reader)
    except OSError as error:
        raise ValueError(f"could not read evaluation dataset: {path}") from error

    if not rows:
        raise ValueError("evaluation dataset contains no examples")

    seen_ids: set[str] = set()
    for row_number, row in enumerate(rows, start=2):
        row_id = (row.get("id") or "").strip()
        headline = (row.get("headline") or "").strip()
        expected = (row.get("expected_sentiment") or "").strip()

        if not row_id:
            raise ValueError(f"row {row_number} has a blank id")
        if row_id in seen_ids:
            raise ValueError(f"duplicate dataset id: {row_id}")
        if not headline:
            raise ValueError(f"row {row_number} has a blank headline")
        if expected not in SENTIMENT_LABELS:
            raise ValueError(
                f"row {row_number} has invalid expected_sentiment: {expected!r}"
            )

        row["id"] = row_id
        row["headline"] = headline
        row["summary"] = (row.get("summary") or "").strip()
        row["expected_sentiment"] = expected
        seen_ids.add(row_id)

    return rows


def run_evaluation(
    dataset_path: str | Path,
    agent_predictor: AgentSentimentPredictor,
    output_path: str | Path | None = None,
) -> dict:
    """Compare the keyword baseline and an injected agent predictor.

    The predictor receives each headline and optional summary. It should
    return one of the shared sentiment labels. A missing label or an
    exception is recorded in a separate ``error`` prediction bucket, so
    it remains in the accuracy denominator without being confused with a
    genuine ``unclear`` prediction. Exception text is not written to the
    report.

    The result is JSON-serializable and can be written to ``output_path``.
    This function does not create an LLM client or perform network calls.
    """

    rows = load_evaluation_rows(dataset_path)
    expected: list[str] = []
    baseline_predictions: list[str] = []
    agent_predictions: list[str] = []
    prediction_rows: list[dict[str, str | None]] = []
    error_count = 0

    for row in rows:
        headline = row["headline"]
        summary = row["summary"] or None
        gold_label = row["expected_sentiment"]
        baseline_label = keyword_baseline(headline, summary)
        agent_error: str | None = None

        try:
            agent_label = agent_predictor(headline, summary)
        except Exception as error:
            agent_label = None
            agent_error = type(error).__name__

        if agent_label is None:
            normalized_agent_label = _PREDICTION_ERROR_LABEL
            if agent_error is None:
                agent_error = "NoLabelReturned"
        elif agent_label not in SENTIMENT_LABELS:
            raise ValueError(
                f"agent predictor returned invalid sentiment for {row['id']}: "
                f"{agent_label!r}"
            )
        else:
            normalized_agent_label = agent_label

        expected.append(gold_label)
        baseline_predictions.append(baseline_label)
        agent_predictions.append(normalized_agent_label)
        prediction_rows.append(
            {
                "id": row["id"],
                "expected": gold_label,
                "keyword_baseline": baseline_label,
                "agent": normalized_agent_label,
                "agent_error": agent_error,
            }
        )
        if agent_error is not None:
            error_count += 1

    result = {
        "schema_version": 1,
        "dataset": str(dataset_path),
        "sentiment_target": "headline_tone",
        "example_count": len(rows),
        "agent_prediction_errors": error_count,
        "metrics": {
            "keyword_baseline": classification_metrics(
                expected, baseline_predictions, labels=SENTIMENT_LABELS
            ),
            "agent": classification_metrics(
                expected, agent_predictions, labels=_AGENT_METRIC_LABELS
            ),
        },
        "predictions": prediction_rows,
    }

    if output_path is not None:
        destination = Path(output_path)
        destination.parent.mkdir(parents=True, exist_ok=True)
        destination.write_text(
            json.dumps(result, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )

    return result
