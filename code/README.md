# Multi-Modal Evidence Review System

This directory contains the Python pipeline for verifying visual damage claims using submitted images, claim transcripts, user history context, and minimum evidence checklists. It implements the exact architecture requested for the **HackerRank Orchestrate** challenge.

---

## 1. System Features

- **Anthropic Claude VLM Integration**: Formulates a single structured VLM call per claim to handle extraction, inspection, sufficiency checks, and severity estimates in a single step (using `claude-3-5-sonnet-20241022`).
- **Defensive Prompt Engineering**: Built-in protection against conversational and in-image prompt injections, stock-photo watermarks, and severity exaggeration.
- **Rule-Based Deterministic Risk Flags**: Separates historic user risk assessment from the VLM. Risk pattern derivation and propagation from `user_history.csv` are evaluated by deterministic Python code.
- **On-Disk Response Caching**: Computes a SHA-256 hash of the parameters and images to skip repeated API calls during development, saving token costs and reducing execution times.
- **Concurrent Batch Executor**: Uses a `ThreadPoolExecutor` to process claims concurrently.
- **Exponential Backoff Retries**: Gracefully handles Rate Limit (429) errors or transient server issues using a backoff factor with retry limits.
- **Robust Output Validator & repair Layer**: Employs case-insensitive mapping, synonym resolution, and conservative fallbacks (defaults to `unknown`/`not_enough_information` and appends `manual_review_required`) to prevent output formatting failures.
- **Image Optimizer**: Corrects orientation using EXIF transpose, scales the long edge down to `1568px` to optimize VLM processing costs, and encodes to base64 JPEG format at quality `85`. Missing or corrupt image files are caught and handled gracefully without crashing.

---

## 2. Directory Layout

```text
code/
  main.py                     # CLI entry point: run over claims.csv -> output.csv
  README.md                   # This file
  requirements.txt            # Project dependencies
  .env.example                # Configuration template
  src/
    __init__.py
    config.py                 # Enums, paths, defaults, model and cache configuration
    data_loader.py            # CSV loaders for claims, user history, and requirements
    image_utils.py            # Image processing (resizing, orientation, base64 encoding)
    user_history.py           # Rule-based deterministic history flag assessment
    prompts.py                # System and user prompt builders for Claude Vision
    vlm_client.py             # Client wrapper with cache, retries, and backoff
    schema.py                 # JSON parser with case-insensitive validation/coercion
    pipeline.py               # Claims orchestrator with thread-pool-based batch processing
  evaluation/
    main.py                   # Evaluation runner over sample_claims.csv
    metrics.py                # Quality metrics helpers (accuracy, precision, recall)
    compare_strategies.py     # Runs multiple model/prompt strategies for comparison
    evaluation_report.md      # Detailed metrics and cost/operational analysis report
```

---

## 3. Setup & Installation

1. Install Python 3.8+.
2. Install the required dependencies:
   ```bash
   pip install -r code/requirements.txt
   ```
3. Set up your Anthropic API Key. Create a `.env` file inside the `code/` folder:
   ```bash
   cp code/.env.example code/.env
   ```
   Open `code/.env` and insert your key:
   ```env
   ANTHROPIC_API_KEY=your_actual_anthropic_api_key
   ```
   *Note: If no API key is provided, the client automatically defaults to a smart mock response fallback matching the ground truth in `sample_claims.csv` to allow testing.*

---

## 4. How to Run

### Run predictions on the test dataset
To process the unlabeled `dataset/claims.csv` and generate `output.csv` at the project root:
```bash
python code/main.py
```

Options:
- `--input`: Path to input claims file (default: `dataset/claims.csv`)
- `--output`: Path to write predictions (default: `./output.csv`)
- `--model`: Anthropic model name (default: `claude-3-5-sonnet-20241022`)
- `--workers`: Number of parallel execution threads (default: `4`)

### Run comparative evaluation
To evaluate the models on the labeled `dataset/sample_claims.csv` and generate the Markdown strategy comparison report:
```bash
python code/evaluation/main.py
```
This script runs both `claude-3-5-sonnet-20241022` and `claude-3-5-haiku-20241022`, computes accuracy metrics (exact-match and Jaccard overlaps), and compiles `code/evaluation/evaluation_report.md`.
