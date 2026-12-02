# Evaluation guide

## What is being evaluated

HeadlineGuard currently evaluates **headline sentiment** against the
`expected_sentiment` labels in a CSV file. The evaluation runner also measures a
small deterministic keyword baseline, so it can later compare the same examples
against an agent sentiment predictor.

This sentiment evaluation does not measure company identification, relationship
verification, exchange listing checks, reviewer quality, or whether a simulated
signal is safe. Those require separate evaluation criteria.

## Datasets

- `data/golden_set.csv` is the labeled reference set used for evaluation. Its
  sentiment target is `headline_tone`, based on the headline and summary.
- `data/dev_set.csv` is a smaller development set for checking behavior while
  changes are being made. Do not treat its small sample as proof of general
  performance.
- Synthetic rows describe hypothetical events. Their labels are examples for
  testing and must not be presented as real historical events.

Keep evaluation examples independent of the implementation being measured.
When revising a label, record the reason in the dataset notes and review the
change independently; do not change labels just to improve a score.

## Metrics

The evaluator reports accuracy, precision, recall, F1, and a confusion matrix.

- **Accuracy** is the fraction of examples whose predicted label matches the
  reference label.
- **Precision** for a label is the fraction of predictions for that label that
  were correct.
- **Recall** is the fraction of reference examples for a label that were found.
- **F1** combines precision and recall. Macro F1 is the unweighted mean of the
  per-label F1 scores, so each sentiment class contributes equally.
- **Support** is the number of reference examples for a label.
- A prediction error is counted separately from the genuine `unclear` label
  and remains in the accuracy denominator.

Small datasets can produce large score changes from one example. Always report
the number of examples and per-label support with aggregate metrics.

## Initial keyword baseline results

These are measured keyword-baseline results from the current datasets. They are
not results for the integrated AI agent.

| Dataset | Correct | Accuracy | Macro F1 |
| --- | ---: | ---: | ---: |
| `data/golden_set.csv` | 16 / 30 | 53.3% | 53.3% |
| `data/dev_set.csv` | 5 / 10 | 50.0% | 44.8% |

The baseline uses a fixed list of positive, negative, and neutral words. It
often misses cases that require combining positive and negative facts, and it
can label sentiment as unclear when the text expresses a view without using one
of its listed terms. The development set is small, so these observations are
diagnostic rather than conclusive.

## Reproduce baseline results

From the repository root, using Python 3.11+ and the project virtual
environment, run:

```bash
PYTHONPATH=src .venv/bin/python - <<'PY'
from headlineguard.evaluation.baseline import keyword_baseline
from headlineguard.evaluation.metrics import classification_metrics
from headlineguard.evaluation.runner import SENTIMENT_LABELS, load_evaluation_rows

for dataset in ("data/golden_set.csv", "data/dev_set.csv"):
    rows = load_evaluation_rows(dataset)
    expected = [row["expected_sentiment"] for row in rows]
    predicted = [
        keyword_baseline(row["headline"], row["summary"] or None)
        for row in rows
    ]
    metrics = classification_metrics(
        expected, predicted, labels=SENTIMENT_LABELS
    )
    macro_f1 = sum(
        scores["f1"] for scores in metrics["per_label"].values()
    ) / len(SENTIMENT_LABELS)
    correct = sum(
        actual == guess for actual, guess in zip(expected, predicted)
    )
    print(dataset, f"{correct}/{len(rows)}", metrics["accuracy"], macro_f1)
PY
```

Expected output:

```text
data/golden_set.csv 16/30 0.5333333333333333 0.5330952380952382
data/dev_set.csv 5/10 0.5 0.44761904761904764
```

## Run an agent comparison

`run_evaluation` accepts a predictor function with this interface:

```python
def agent_predictor(headline: str, summary: str | None) -> str | None:
    ...
```

Pass the actual sentiment predictor to `run_evaluation` and provide an output
path to save the report. For example, once a project-owned offline adapter is
available:

```python
from headlineguard.evaluation.runner import run_evaluation
from my_agent_adapter import predict_sentiment

report = run_evaluation(
    "data/golden_set.csv",
    predict_sentiment,
    "results/golden_agent_comparison.json",
)
```

Use the same dataset and sentiment target for the baseline and agent. Keep the
predictor deterministic for repeatable comparisons, or document its model,
configuration, and variability. The runner itself does not create an LLM
client, access the network, or require API credentials. Do not publish an agent
comparison until the adapter calls the actual agent and its results have been
verified.

## Reporting checklist

For each published run, record the dataset path and revision, date, example
count, sentiment target, predictor/model version, aggregate metrics, per-label
metrics and support, and prediction-error count. Keep raw reports under
`results/`. Explain limitations and unexpected errors. Never imply that
sentiment accuracy proves entity verification or trading performance; the
application only produces simulated academic outputs and does not place trades.
