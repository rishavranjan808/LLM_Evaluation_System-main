# LLM Evaluation System

**An evaluation lab for measuring RAG quality, comparing experiments, and inspecting LLM performance.**

A LangChain-based RAG pipeline evaluated against a 20-question penguin research dataset using DeepEval. The project combines automated answer generation, LLM-as-a-judge evaluation, saved experiment results, and a Streamlit dashboard for comparing evaluation runs.

One RAG pipeline. Four evaluation metrics. Three saved experiments.

![Python](https://img.shields.io/badge/Python-3.12%2B-3776AB?logo=python&logoColor=white)
![DeepEval](https://img.shields.io/badge/Evaluation-DeepEval-147D64)
![LangChain](https://img.shields.io/badge/RAG-LangChain-1C3C3C)
![OpenAI](https://img.shields.io/badge/Models-OpenAI-412991?logo=openai&logoColor=white)
![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![uv](https://img.shields.io/badge/Packages-uv-DE5FE9)

## Results

Three saved evaluation runs against the same 20-question dataset.

| Evaluation Metric | Run 1 | Run 2 | Run 3 |
|---|---:|---:|---:|
| Answer Relevancy | 0.988 | **1.000** | **1.000** |
| Faithfulness | **1.000** | **1.000** | **1.000** |
| Contextual Relevancy | 0.733 | 0.781 | **0.787** |
| Correctness | 0.900 | **0.915** | 0.890 |

<sub>Scores are saved experiment averages, not guaranteed reproducible results. DeepEval's LLM-based judges can produce variations across reruns.</sub>

**Key observations**

- Answer relevancy reached 1.000 in the second and third runs.
- Faithfulness remained at 1.000 across all three saved experiments.
- Contextual relevancy improved from 0.733 to 0.787.
- Correctness peaked at 0.915 in the second experiment.

The three runs are evaluation snapshots of the same RAG implementation, not three separate retrieval architectures.

## What you can do with it

- **RAG Evaluation** — Run the same 20 questions against the active RAG pipeline and collect generated answers and retrieved contexts.
- **Answer Relevancy** — Measure how directly generated responses address the original questions.
- **Faithfulness** — Evaluate whether generated answers are supported by retrieved context.
- **Contextual Relevancy** — Measure the relevance of retrieved information to the input question.
- **Correctness** — Compare generated answers against expected reference answers using DeepEval GEval.
- **Experiment Tracking** — Store evaluation outputs and metric summaries across multiple runs.
- **Evaluation Dashboard** — Compare saved experiment scores, inspect individual runs, and identify the best-performing run for each metric.

## Architecture

```mermaid
flowchart TD
    PDF[Penguins_ACL.pdf] --> READER[PDF Text Extraction]
    READER --> CHUNK[Document Chunks]
    CHUNK --> EMB[OpenAI Embeddings]
    EMB --> VS[LangChain InMemoryVectorStore]

    Q[Evaluation Dataset - 20 Questions] --> RUNNER[Evaluation Runner]
    RUNNER --> AGENT[LangChain RAG Agent]
    AGENT --> TOOL[Retrieval Tool]
    TOOL --> VS

    VS --> CTX[Retrieved Context]
    CTX --> LLM[GPT-4o]
    LLM --> ANSWER[Generated Answer]

    ANSWER --> RESULTS[Evaluation Results]
    CTX --> RESULTS

    RESULTS --> METRICS[DeepEval Metrics]
    METRICS --> SCORED[Scored Evaluation Results]
    SCORED --> SUMMARY[Experiment Summary]
    SUMMARY --> DASH[Streamlit Dashboard]
```

## Evaluation Metrics

| Metric | DeepEval Implementation | Evaluation Focus |
|---|---|---|
| Answer Relevancy | `AnswerRelevancyMetric` | Question-to-answer relevance |
| Faithfulness | `FaithfulnessMetric` | Answer support from retrieved context |
| Contextual Relevancy | `ContextualRelevancyMetric` | Retrieval quality |
| Correctness | `GEval` | Answer correctness against reference answers |

All four metrics use a configured threshold of `0.7`.

The evaluation scripts use DeepEval's batch evaluation interface, with scored outputs stored as JSONL files for subsequent analysis.

## Dashboard

A Streamlit dashboard brings the saved evaluation experiments into one comparison interface.

![Evaluation dashboard comparing saved experiment runs](screenshots/Screenshot_1.png)

- **Experiment Comparison** — View metric averages across all three saved runs.
- **Metric Visualization** — Compare answer relevancy, faithfulness, contextual relevancy, and correctness.
- **Run Inspector** — Inspect individual experiment labels, retriever configuration, test counts, and metric scores.
- **Best Metric Scores** — Identify the highest-scoring experiment for each evaluation metric.

![Metric comparison chart](screenshots/Screenshot_4.png)

![Individual experiment inspector](screenshots/Screenshot_2.png)

![Best score by metric](screenshots/Screenshot_3.png)

## Project Structure

```text
LLM-Evaluation-System/
│
├── RAG1/
│   ├── agent.py                  # LangChain RAG agent
│   ├── tools.py                  # Retrieval tool and top-k configuration
│   ├── indexing.py               # Embedding and vector indexing
│   ├── file_reader.py            # PDF text extraction
│   ├── prompts.py                # System prompts
│   └── objects.py                # Structured response schema
│
├── pdfs/
│   └── Penguins_ACL.pdf          # Source research document
│
├── versions/
│   ├── v1/                       # First evaluation run
│   ├── v2/                       # Second evaluation run
│   └── v3/                       # Third evaluation run
│
├── single_tests/                 # Individual DeepEval metric tests
├── screenshots/                  # Dashboard screenshots
├── eval_dataset.jsonl            # 20-question evaluation dataset
│
├── experiment_v1.jsonl           # Saved evaluation summary
├── experiment_v2.jsonl           # Saved evaluation summary
├── experiment_v3.jsonl           # Saved evaluation summary
│
├── dashboard.py                  # Streamlit comparison dashboard
├── compare_experiments.py        # Experiment comparison helper
├── save_experiment.py            # Evaluation summary utility
├── pyproject.toml
├── uv.lock
└── README.md
```

The `versions/v1`, `versions/v2`, and `versions/v3` directories contain evaluation scripts and saved outputs. All three runners import the same `RAG1.agent.ask` implementation.

## Running it

**Requirements:** Python 3.12+, uv, and an OpenAI API key.

```bash
# Install dependencies
uv sync

# Configure environment
# Create .env in the repository root
OPENAI_API_KEY=your_openai_api_key
```

### Run an evaluation

```bash
# Generate RAG responses
uv run --env-file .env python versions/v3/eval_runner3.py

# Evaluate generated responses
uv run --env-file .env python versions/v3/eval_all_metrics3_fast.py

# Generate experiment summary
uv run python versions/v3/evaluation_summary3.py
```

Use the corresponding scripts in `versions/v1/` or `versions/v2/` to run other experiment configurations.

### Run individual metric tests

```bash
uv run --env-file .env python single_tests/test_single_eval_answer_relevancy.py

uv run --env-file .env python single_tests/test_single_eval_faithfulness.py

uv run --env-file .env python single_tests/test_single_eval_context_relevancy.py

uv run --env-file .env python single_tests/test_single_eval_correctness.py
```

### Launch the dashboard

```bash
uv run streamlit run dashboard.py
```

## Implementation Notes

- **RAG Pipeline:** PyMuPDF, LangChain, OpenAI `text-embedding-3-large`, and `InMemoryVectorStore`.
- **Generation:** OpenAI GPT-4o with retrieval through the `collecting_info` tool.
- **Evaluation:** DeepEval with three metric classes and GEval.
- **Dataset:** 20 question-and-reference-answer pairs based on `Penguins_ACL.pdf`.
- **Retrieval:** Configured through the `k` parameter in `RAG1/tools.py`.
- **Storage:** Evaluation results, scored JSONL outputs, and experiment summaries.
- **Dashboard:** Streamlit reads the three root-level experiment summary files.

## Limitations

- Evaluation is limited to one research PDF and a 20-question dataset.
- The vector store is in-memory and rebuilt during initialization.
- DeepEval judge scores can vary between executions.
- Evaluation runs require API calls and may incur OpenAI usage costs.
- Experiment scripts use some hard-coded input and output filenames.
- Saved retriever labels should be interpreted alongside the actual configuration used during each run.
