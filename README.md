# Lumbr

**Evaluating retrieval strategies and fine-tuning for a RAG assistant over company-internal knowledge.**
CISC 6000 Deep Learning, Group 10: Patricia Angeles, John Chester, Jieun Jeong.

Lumbr answers employee questions over [EnterpriseRAG-Bench](https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench)
(512K synthetic documents from the fictional company Redwood Inference) with citations.
The study compares six retrievers (BM25, small/large dense, fine-tuned small dense,
hybrid, hybrid + reranker) with the generator held fixed. The full proposal is in
`Group10-Lumbr_RAG_Assistant.docx`.

## Getting started

**Read [`docs/COLAB_SETUP.md`](docs/COLAB_SETUP.md) first.** It covers the GitHub token,
Colab Secrets, the shared Drive folder, and the bootstrap cell every notebook starts with.

Then open [`notebooks/00_setup_and_download.ipynb`](https://colab.research.google.com/github/JohnAChester/lumbr/blob/main/notebooks/00_setup_and_download.ipynb)
in Colab and run it top to bottom.

## Layout

```
src/lumbr/          shared Python code: import this from notebooks
  paths.py          the one place that defines where data lives (Drive vs. local disk)
  data.py           HF release: questions + cross-check copy of the documents (pinned revision)
  sources.py        structured source JSON from the benchmark's GitHub repo (our source of truth)
  schema.py         the passage schema: ids, header, validation, JSONL io
  chunk.py          documents -> passages (<= 512 tokens for both R2 and R3 tokenizers)
  sample.py         the v0 1K-doc passage sample (#3)
  subsample.py      which docs get indexed: gold + BM25/R2 look-alikes + random fill (#5)
  passages.py       the full passage file for the subsample, resumable (#4)
  survey.py         per-source field survey (#2)
  generate.py       the fixed answer generator: top-5 passages + neighbours -> cited answer or abstention (#14)
  prompts/answer.json  the generator prompt; its SHA-256 is recorded in every run (#14)
notebooks/
  00_template.ipynb             copy this to start a new notebook
  00_setup_and_download.ipynb   one-time data download + sanity checks
  01_john_inspect_sources.ipynb build raw/erb_json.parquet, coverage checks, survey (#2)
  02_john_chunk_sample.ipynb    build processed/sample_passages.jsonl (#3)
  04_john_subsample_bm25.ipynb  BM25 look-alikes for the subsample, CPU (#5)
  05_john_subsample_r2.ipynb    R2 look-alikes + assemble splits/subsample_doc_ids.txt, GPU (#5)
  17_john_generator.ipynb       answer generator over the R1 dev run, prompt tuning, GPU (#14)
splits/             committed ID lists: subsample_doc_ids.txt + manifest (#5)
demo/
  backend/          the demo search service: R2 retrieval + the study sources and messages (#18)
  build/            builds its artifacts, threshold, questions and parse cases (#18)
  content/          colleague DMs and parse cases for the demo site (#18)
  03_john_full_passages.ipynb   build processed/passages.jsonl (#4)
docs/
  COLAB_SETUP.md    team setup guide
  SCHEMA.md         passage schema (#1): read this before building on the passages
  SOURCES.md        per-source findings, metadata mapping, data quirks (#2)
tests/              pytest (`pip install -e .[dev]`, then `pytest`)
```

**Models (D3):** R2 = `BAAI/bge-base-en-v1.5`, R3 = `Qwen/Qwen3-Embedding-4B`, R4 = R2 fine-tuned.

Notebooks are named `NN_<track>_<topic>.ipynb` and each has a single owner.

| Track | Owner | Drive folders written |
|---|---|---|
| Preprocessing, chunking, generator, demo | John | `processed/`, `runs/` |
| Retrieval (R1–R3, R5), indexes, evaluation | Patricia | `indexes/`, `runs/` |
| Synthetic Q&A, hard negatives, R4 fine-tuning | Jieun | `synth/`, `models/` |
| Reranker (R6) | everyone | `indexes/r6*`, `runs/` |

## Data rule

Benchmark **questions** must never be used for training. R4 trains only on synthetic
questions generated from corpus passages. The 100-question dev split is used for early
stopping and tuning, and the 400 test questions only for final reporting.

## Final deliverable: what's included and how to reproduce

Lumbr spans more than this repository: large data and indexes on Google Drive, GPU notebooks
run in Colab, a hosted generator, and a live demo server. The archive holds everything that is
code or documentation; the rest is linked below and can be rebuilt with the notebooks here.

### In the archive

| What | Where |
|---|---|
| Shared Python code (chunking, retrieval, generation, judging, statistics) | `src/lumbr/` |
| Every notebook, numbered in run order, one owner each | `notebooks/` |
| Scripts that rebuild the results tables and figures | `scripts/` |
| Results: retrieval, answers, significance, agreement, latency | `results/*.md`, `results/*.json` |
| Report figures (and slide versions) | `results/figures/` |
| The generator prompt (v7) | `src/lumbr/prompts/answer.json` |
| Split and subsample ID lists | `splits/` |
| Demo search service, its build scripts and content | `demo/` |
| Demo server setup (Lightsail, nginx, systemd, IAM template) | `deploy/` |
| Design notes: schema, sources, demo, decisions | `docs/` |
| Tests (run in CI on every PR) | `tests/` |

### Not in the archive

| What | Size | Where |
|---|---|---|
| Benchmark source data | 2.5 GB | Drive `lumbr-data/raw/` |
| The 772,960-passage file (2.0 GB) and other processed files | 4.0 GB | Drive `lumbr-data/processed/` |
| Indexes: BM25 Lucene 1.2 GB, R2 3.6 GB, R3 4.0 GB, R4 1.3 GB | 10.1 GB | Drive `lumbr-data/indexes/` |
| Synthetic training questions and hard negatives for R4 | 0.4 GB | Drive `lumbr-data/synth/` |
| Fine-tuned R4 model (with checkpoints) | 3.1 GB | Drive `lumbr-data/models/` |
| Every run: retrieved IDs, answers, judge verdicts, `meta.json` | 43 MB | Drive `lumbr-data/runs/` |
| **Total `lumbr-data/`** | **20.1 GB** | |
| Base models: bge-base-en-v1.5, Qwen3-Embedding-4B, bge-reranker-v2-m3, Qwen3.5-9B | | Hugging Face (downloaded on first use) |
| Demo site (UI and game) | | `personal_site` repository |
| Live demo | | https://johnchester.dev/projects/lumbr-enterprise-rag/demo |

No secrets are in the archive. The demo backend key, Hugging Face token, LLM API key and
Anthropic API key (for the judge) come from environment variables or Colab Secrets; supply your own.

### Setup

Python 3.10+. Each stage installs only what it needs (see `pyproject.toml`):

```bash
pip install -e ".[dev]"          # core + tests
pytest                           # no data or GPU needed
```

| Extra | For |
|---|---|
| `bm25` | R1 (Pyserini; needs Java 21+) |
| `retrieval` | R2, R3, R4 dense retrieval, RRF, evaluation |
| `subsample` | choosing the indexed subsample |
| `train` | fine-tuning R4 |
| `generate` | the answer generator (vLLM; needs a GPU) |
| `judge` | the LLM judge (Anthropic API) |
| `demo`, `demo-b0`, `demo-build` | the demo search service and its artifacts |
| `figures` | `scripts/figures.py`, `figures_slides.py`, `architecture.py` |

Notebooks run in Colab. Start with [`docs/COLAB_SETUP.md`](docs/COLAB_SETUP.md); every notebook
reads and writes through `src/lumbr/paths.py`. Off Colab, set `LUMBR_DRIVE` to a local copy of
`lumbr-data`.

### Reproducing the study

Run the notebooks in number order. Each stage reads the previous stage's output from `lumbr-data`.

| Stage | Notebooks | Output | GPU |
|---|---|---|---|
| 1. Data, chunking, subsample | 00–05 | `raw/`, `processed/passages.jsonl`, `splits/` | 05 only |
| 2. Dev/test split | 06 | `processed/` | |
| 3. Retrievers R1–R3, R5, R6 on dev | 07–09, 11 (R2), 12 (error analysis), 13 (R5), 14 (R6) | `indexes/`, `runs/` | dense, R6 |
| 4. R4: synthetic questions, filter, hard negatives, fine-tuning | 10–13 (Jieun), 15, then 17 (R4 + R6) | `synth/`, `models/`, `runs/` | yes |
| 5. Generator and prompt rounds (dev) | 17, 20 | `runs/gen_*_dev_*` | yes (L4) |
| 6. Test retrieval and generation | 16, 21 | `runs/*_test_*` | yes (L4) |
| 7. Judge, hand-scoring, analysis, latency | 22–25 | `results/` | 25 only |
| Demo: small-reranker check, B0 artifacts | 18, 19 | Hugging Face (private) | optional (18) |

Then, on a CPU:

```bash
python scripts/dev_table.py           # results/dev_table.md (needs LUMBR_DRIVE)
python scripts/figures.py             # report figures from results/*.md
python scripts/figures_slides.py      # slide versions
python scripts/architecture.py        # architecture diagram (add --slides for the dark version)
```

The test set is held out: test runs are made once, and their notebooks stop if the prompt hash
or GPU type doesn't match. Every run folder records its git commit, prompt hash, model and GPU.

### Running the demo locally

The demo's search service is in `demo/backend/` (see its README). The quickest path is the
1,000-document sample build, which needs no Java. The full B0 service (BM25 + R4 over the
whole subsample) is built by notebook 19 and set up on a server with `deploy/lightsail/setup.sh`
(see `deploy/README.md`).
