
# HeadlineGuard

An agentic AI system for evidence-based financial news
verification and simulated decision-making.

> Academic project. No real trades, financial advice,
> or price predictions.

## Problem Statement

Financial news headlines can contain ambiguous company
names, product names, brands and references to unrelated
individuals.

Traditional keyword-based systems may incorrectly
associate such headlines with listed companies simply
because their names are similar.

HeadlineGuard addresses this problem by investigating
the actual entity mentioned in a headline before
generating a simulated decision.

## Proposed Solution

HeadlineGuard combines autonomous investigation,
structured evidence collection, independent verification
and deterministic decision rules.

Instead of immediately trusting a keyword match, the
agent can investigate a company's identity, determine
its listing status, evaluate supporting evidence and
hold uncertain conclusions for further consideration.

## Key Features

### Implemented Agent Core

- Structured headline and entity extraction.
- Dynamic LLM-driven tool selection.
- Multi-step investigation.
- Structured verdict submission.
- Evidence provenance validation.
- Reviewer-driven self-correction.
- Configurable execution budgets.
- Deterministic decision policy.
- Sentiment voting integration.
- Verified entity memory safeguards.
- Structured investigation events.
- Command-line interface.
- Offline unit, integration and scenario tests.

### Planned Production Integration

- NSE and BSE listing database.
- Web search and article retrieval.
- RSS news ingestion.
- Persistent SQLite storage and entity memory.
- Streamlit dashboard.
- Dataset-based evaluation and baseline comparisons.

## Architecture

```mermaid
flowchart TD
    A[News Headline] --> B[Entity Extraction]
    B --> C[Resolver Agent]
    C --> D[Investigation Tools]
    D --> C
    C --> E[Structured Verdict]
    E --> F[Independent Reviewer]
    F --> G{Review Passed?}
    G -->|Revision permitted| C
    G -->|Yes| H[Sentiment Voting]
    G -->|Rejected| I[Held Decision]
    H --> J[Decision Policy]
    J --> K[Simulated Decision]
    J --> I
```

The diagram represents a simplified intended workflow.
Additional branches, execution limits and error-handling
paths are documented in the architecture document.

For detailed architecture, see
[Agent Architecture](docs/architecture.md).

## Why Agentic AI?

Unlike a fixed sequence of API calls, HeadlineGuard's
resolver dynamically chooses its next investigation tool
based on previous observations.

The system demonstrates:

| Capability | Implementation |
|---|---|
| Perception | Structured entity extraction |
| Planning | Dynamic tool selection |
| Action | Investigation tool execution |
| Observation | Tool-result processing |
| Reflection | Independent verdict review |
| Self-correction | Reviewer-driven revisions |
| Memory | Previously verified company facts |
| Termination | Bounded execution and structured verdicts |

## Technology Stack

| Technology | Purpose |
|---|---|
| Python | Core application |
| Pydantic | Data validation |
| Pydantic Settings | Configuration |
| OpenAI SDK | Model communication |
| OpenRouter | Model-provider gateway |
| Tenacity | Retry handling |
| SQLite | Intended persistent storage |
| Streamlit | Intended application interface |
| Pytest | Automated testing |
| Mermaid | Architecture diagrams |

## Project Structure

The following represents the intended repository
structure, including team integration modules.

```text
HeadlineGuard/
├── app/
├── config/
├── data/
├── docs/
│   └── architecture.md
├── results/
├── scripts/
├── src/
│   └── headlineguard/
│       ├── agent/
│       │   ├── extraction.py
│       │   ├── pipeline.py
│       │   ├── policy.py
│       │   ├── prompts.py
│       │   └── resolver.py
│       ├── evaluation/
│       ├── storage/
│       ├── tools/
│       ├── verification/
│       ├── config.py
│       ├── llm.py
│       └── models.py
├── tests/
├── .env.example
├── .gitignore
├── pyproject.toml
├── requirements.txt
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.11 or newer.
- Git.
- OpenRouter API credentials for live execution only.

### Installation

Clone the repository:

```bash
git clone https://github.com/dhhhhruv/HeadlineGuard.git
cd HeadlineGuard
```

Create a virtual environment:

```bash
python3 -m venv .venv
```

Activate it on macOS or Linux:

```bash
source .venv/bin/activate
```

On Windows PowerShell:

```powershell
.venv\Scripts\Activate.ps1
```

Install project dependencies:

```bash
python -m pip install -r requirements.txt
python -m pip install -e .
```

Create a local configuration file:

```bash
cp .env.example .env
```

On Windows PowerShell:

```powershell
Copy-Item .env.example .env
```

Never commit `.env` or API credentials.

## Configuration

Configuration is managed through environment variables
and validated using Pydantic Settings.

| Variable | Default | Purpose |
|---|---|---|
| OPENROUTER_API_KEY | Unset | Model gateway credential |
| AGENT_MODEL | Unset | Extraction and resolver model |
| REVIEWER_MODEL | Unset | Independent reviewer |
| VOTER_MODELS | Unset | Sentiment classification models |
| TEMPERATURE | 0 | Sampling temperature |
| MAX_TOOL_CALLS | 6 | Initial tool allowance |
| MAX_AGENT_TURNS | 10 | Resolver turns per round |
| MAX_REVISIONS | 2 | Additional investigation rounds |
| MIN_CONFIDENCE | 0.75 | Minimum verdict confidence |
| LLM_TIMEOUT_S | 40 | Request timeout |
| LLM_MAX_RETRIES | 2 | Transient-error retries |
| MEMORY_TTL_DAYS | 30 | Intended memory freshness period |
| TOOL_MODE | live | Tool execution mode |

Refer to `.env.example` for additional configuration
variables.

## Execution Budgets

Each investigation has bounded model and tool usage.

With the default configuration:

- Initial investigation: six tool calls and ten turns.
- Maximum reviewer-driven revisions: two.
- Each revision grants two additional tool calls.
- Each revision receives another bounded turn allowance.
- Maximum cumulative investigation tool calls: ten.
- Maximum cumulative resolver turns: thirty.

These limits exclude extraction, independent review,
sentiment classification and underlying request retries.

## Command-Line Interface

View the available arguments:

```bash
python -m headlineguard.agent.pipeline --help
```

Once production dependencies and model configuration
are available, the command syntax is:

```text
python -m headlineguard.agent.pipeline "HEADLINE"
```

Optional arguments:

| Argument | Purpose |
|---|---|
| --summary | Additional headline context |
| --link | Source article URL |
| --no-reviewer | Disable review for controlled evaluation |
| --single-voter | Use single-model sentiment evaluation |

The CLI displays structured investigation events followed
by the final Decision object as JSON.

## Testing

The agent-core tests use scripted model responses and
mocked external dependencies.

No API key or network connection is required for these
offline tests.

Run the complete available test suite:

```bash
python -m pytest -q
```

Run the agent-specific tests:

```bash
python -m pytest tests/test_agent_*.py -v
```

Run pipeline integration tests:

```bash
python -m pytest tests/test_agent_pipeline.py -v
```

Run scenario tests:

```bash
python -m pytest tests/test_agent_scenarios.py -v
```

### Offline Demonstration

The following tests demonstrate individual investigation
capabilities using fictional data.

**Complete pipeline:**

```bash
python -m pytest tests/test_agent_pipeline.py::test_complete_successful_pipeline -v
```

**Entity name collision:**

```bash
python -m pytest tests/test_agent_scenarios.py::test_name_collision_requires_investigation -v
```

**Reviewer-driven self-correction:**

```bash
python -m pytest tests/test_agent_pipeline.py::test_failed_review_then_successful_revision -v
```

**Budget exhaustion:**

```bash
python -m pytest tests/test_agent_scenarios.py::test_pipeline_budget_exhaustion_is_held -v
```

**Unexpected model failure:**

```bash
python -m pytest tests/test_agent_scenarios.py::test_partial_trace_survives_agent_failure -v
```

These tests demonstrate controlled software behaviour,
not real-world model accuracy.

## Example Investigation Trace

The following is an illustrative offline scenario
using fictional company information.

```text
Input: Example Technologies reports strong earnings

extraction
tool_call
tool_result
verdict
review
vote
decision
```

The final Decision contains the investigation outcome,
company identity, evidence references, verification
results, execution metrics and explanatory reason code.

Unresolved or unsupported conclusions are held rather
than treated as verified results.

## Team Responsibilities

| Member | Assigned Work Package |
|---|---|
| Dhruv Mehta | Agent core, shared infrastructure, pipeline, automated agent tests and architecture documentation |
| Debangshu | Investigation tools, listing data, persistent storage, memory and application interface |
| Srishti | Independent review, sentiment voting, evaluation datasets, metrics and analysis |

The table describes assigned responsibilities rather
than confirmed completion of every component.

## Development Workflow

- Feature branches for individual contributions.
- Meaningful, logically scoped commits.
- Pull requests and peer review.
- Protected main branch.
- Automated testing before integration.
- Environment-based credential management.

## Limitations

- Only one primary entity is investigated per headline.
- Listing information may become stale or incomplete.
- Language models can misinterpret genuine evidence.
- Independent reviewers can also make mistakes.
- Multiple models may share classification biases.
- Prompt-injection mitigations are not comprehensive.
- Confidence values are not calibrated probabilities.
- Offline tests do not measure real-world accuracy.
- Complete production integration requires verification.

## Current Integration Status

The agent-core implementation is available through its
development branches and pull requests.

Offline integration and scenario testing have been
performed using controlled dependencies.

Production tools, persistent storage, live model
compatibility, application integration and empirical
evaluation require separate verification.

Refer to the repository's pull requests for the latest
integration status.

## Ethics and Disclaimer

HeadlineGuard is developed exclusively as an academic
agentic AI project.

It does not execute financial transactions, predict stock
prices or provide investment recommendations.

Its outputs must not be interpreted as verified financial
advice.

## Acknowledgements

This project uses open-source Python libraries and
OpenAI-compatible model interfaces.

AI-assisted development was used for implementation
guidance, code drafting, testing and documentation.

External datasets, APIs and additional implementation
sources should be attributed in their corresponding
documentation once integrated.
