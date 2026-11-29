# VeriSheet — Agentic Spreadsheet Analysis (Starter Repository)

This repository is a **contract-first implementation scaffold** for the VeriSheet capstone. It gives six contributors clear module ownership, shared Pydantic contracts, function/class definitions, mock fixtures, test placeholders, and -style implementation stories.

> **Important:** This is intentionally not a finished application. Functions marked `####CODE HERE` are implementation work assigned to a team member. They raise `NotImplementedError` until completed. Do not mistake a successful import for a completed feature.

## Project goal

A user uploads an unfamiliar XLSX/CSV workbook and asks an analytical question. The system profiles the workbook, retrieves applicable definitions, plans an analysis with Qwen3-8B, executes approved Python/Pandas/DuckDB operations in a restricted environment, independently verifies numerical and plotted results, and returns an evidence-backed answer or a clarification/refusal.

## Model and service decisions

- **LLM:** Qwen3-8B through an OpenAI-compatible chat-completions endpoint. Planner and semantic critic use separate prompts but the same configured model endpoint.
- **Embeddings:** `BAAI/bge-small-en-v1.5` through `sentence-transformers`.
- **Vector index:** FAISS CPU (local index). Keep retrieved context grounded in source documents and cite its source identifiers.
- **Numerical verification:** deterministic Python/Pandas/DuckDB. Do not use Qwen as the authority for numeric correctness.
- **Charts:** Matplotlib or Plotly. Chart arrays must be derived from the executed result table, never generated as model-authored values.
- **UI:** Streamlit.
- **Sandbox:** separate non-privileged process/container with no network, limited resources, read-only input and a writable artifact directory. AST checks are defense-in-depth, not the security boundary.

No additional generative model is required for the baseline scope.

## Quick start

```bash
python -m venv .venv
# Windows PowerShell: .venv\\Scripts\\Activate.ps1
# macOS/Linux: source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt          # add requirements-local-embeddings.txt only for offline local BGE
pip install -e .
cp .env.example .env  # Windows: copy .env.example .env
```

Fill in `.env` (never commit it):

| Variable | Value |
|---|---|
| `QWEN_API_BASE` / `QWEN_API_KEY` | your group's Track B URL and key (group 046-065: `…:1034/v1`) |
| `QWEN_MODEL` | `Qwen/Qwen3-8B` |
| `QWEN_CA_CERT` | `config/vm04-ca.crt` (your group's certificate) |
| `EMBEDDING_API_BASE` / `EMBEDDING_API_KEY` | the shared embedding API and key |
| `EMBEDDING_CA_CERT` | `config/vm02-ca.crt` |

Put the course CA certificates in `config/`. The files `*.crt`, `.env` and key files are git-ignored.
TLS verification stays on. Never commit `.env` or credentials, and never paste a key into prompts,
traces or screenshots. If a key is exposed, ask the coordinator for a replacement.

```bash
python scripts/p3_api_check.py   # Qwen reachable?
python scripts/build_index.py    # retrieval index (embedding API)
python -m pytest -q              # unit, integration, security and UI tests (offline)
streamlit run app.py             # UI at http://localhost:8501 (Analyse + Traces pages)
```

### Docker

```bash
docker build --pull -t verisheet .
docker run --rm -p 8501:8501 --env-file .env -v "$PWD/config:/app/config:ro" verisheet
```

The image holds no keys or certificates: `.env` is passed at run time and `config/` is mounted
read-only. The retrieval index is built on first start.

## Project commands

```bash
python scripts/prepare_data.py --seed 42                     # Person 1 (not yet implemented)
python scripts/generate_gold.py --config config/tasks.yaml   # Person 1 (not yet implemented)
python experiments/build_smoke_set.py                        # P6 smoke set from the fixtures
python experiments/run.py --system all --split dev --questions experiments/smoke/questions.jsonl --out results/experiments/smoke
python experiments/run.py --system full --split test         # needs Person 1's frozen questions
python experiments/inject_errors.py --suite 20_cases
python experiments/score.py --results results/experiments/smoke --gold experiments/smoke/gold.jsonl --out results/experiments/smoke/score_summary.json
python experiments/ablate.py --runs results/experiments/smoke --gold experiments/smoke/gold.jsonl --out results/experiments/smoke/ablation.json
streamlit run app.py
```
