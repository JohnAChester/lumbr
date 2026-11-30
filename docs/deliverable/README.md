# Lumbr: Final Project Deliverable

**Evaluating retrieval strategies and fine-tuning for a RAG assistant over company-internal knowledge**
CISC 6000 Deep Learning, Fall 2026, Group 10: Patricia Angeles, John Chester, Jieun Jeong

This file is the technical report for the archive: what each folder holds, how the prototype runs,
and how to reproduce the study. The written project report is in `1_Final_Report/`.

## Summary

Lumbr answers employee questions over [EnterpriseRAG-Bench](https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench),
512K synthetic documents (Slack, Confluence, Jira, GitHub, email and more) from a fictional company,
Redwood Inference. It answers with numbered citations, or declines when its sources don't cover the
question. The study holds the generator fixed (Qwen3.5-9B, temperature 0) and compares six retrievers
on 139K indexed documents (772,960 passages), with 100 dev questions for tuning and 400 held-out test
questions for reporting:

| | Retriever | Test Recall@10 |
|---|---|---|
| R1 | BM25 (Pyserini) | 0.688 |
| R2 | bge-base-en-v1.5 (110M) | 0.506 |
| R3 | Qwen3-Embedding-4B | 0.634 |
| R4 | bge-base fine-tuned on synthetic questions (ours) | 0.629 |
| R5 | RRF(R1, R3) | 0.753 |
| R5 + R6 | R5, reranked by bge-reranker-v2-m3 | **0.789** |
| R1 + R4 + R6 | RRF(R1, R4), reranked | 0.782 |
| B0 | RRF(R1, R4), the live demo's setup | 0.721 |

Recall is measured on the 376 test questions that have gold documents. Fine-tuning lifted the 110M
model from R2 to the level of the 4B model (R4 vs R3 not significant after Holm correction), and with
BM25 and the reranker it ties the best setup (R1 + R4 + R6 vs R5 + R6 not significant) at a fraction
of the serving cost.
With the generator unchanged, better retrieval raised answer correctness from 34.8% (R2) to 60.0%
(R5 + R6) and cut false refusals from 44.0% to 20.1%.

## What's in this archive

| Folder | Deliverable |
|---|---|
| `1_Final_Report/` | (1) The final project report |
| `2_Project_Proposal/` | (2) The project proposal, revised version |
| `3_Presentation/` | (3) The in-class presentation (PowerPoint and PDF) |
| `4_Source_Code/lumbr/` | (4) The full source code and documentation: Python package, notebooks, scripts, tests, results, figures |
| `4_Source_Code/demo_site/` | (4) The demo website's Lumbr code (an excerpt of a larger Next.js site) |
| `5_Prototype/` | (5) The prototype: live demo link, run scripts for a local copy, and a sample dataset |

## The prototype

**Live demo: https://johnchester.dev/projects/lumbr-enterprise-rag/demo**

"First Day at Redwood" puts the visitor in a new employee's seat. Colleagues send questions in a chat
window, the visitor asks Lumbr, and Lumbr answers with citation chips that open the source passage.
The live search service runs the demo setup B0 (BM25 + the fine-tuned R4 fused by RRF) over all
772,960 passages on a 4 GB AWS Lightsail server, CPU only, with the R4 encoder in ONNX Runtime and a
float16 FAISS index. Its status is at https://api.johnchester.dev/health.

`5_Prototype/` runs the same search service on your own machine over a 1,000-document sample, with no
GPU, Java or accounts. See `5_Prototype/README.md`.

## System architecture

The diagram is `4_Source_Code/lumbr/results/figures/architecture.png`.

**Offline (indexing and training).** The corpus is subsampled to 139K documents (every gold document,
BM25 and dense look-alikes, and a random fill) and chunked into passages of at most 512 tokens, each
with a dated header. Four indexes are built: R1 BM25 (Lucene), and FAISS indexes for R2, R3 and R4.
R4 is bge-base fine-tuned with cached multiple-negatives ranking loss (InfoNCE) on 53K synthetic
questions written by Qwen3-8B from corpus passages, with hard negatives from BM25 and R2, a
cross-encoder filter and false-negative guards, and early stopping on dev Recall@10. Benchmark
questions are never used for training.

**Online (answering).** A question goes to first-stage retrieval (one retriever, or RRF fusion with
k = 60), an optional cross-encoder reranker over the top 50, then small-to-big context: the top 5
hits plus their neighbouring chunks, merged per document and numbered [1]–[5]. The generator writes a
cited answer or a fixed abstention line. A parser maps the citation numbers back to document IDs and
detects abstentions. Every run records its retrieved IDs, answers, prompt hash, model, GPU and commit.

**Evaluation.** Recall@10 per retriever; answer correctness from an LLM judge (Claude Sonnet, Batch
API), checked against three human raters on 50 answers; citation support; paired significance tests for
retrieval (bootstrap confidence intervals and sign-flip permutation tests, Holm-corrected); and
per-component latency on an L4 GPU.

## Source code

`4_Source_Code/lumbr/` is the project's GitHub repository (https://github.com/JohnAChester/lumbr).
Its `README.md` describes the layout and the full reproduction steps. The main parts:

| Path | What |
|---|---|
| `src/lumbr/` | Shared Python package: data loading, chunking, subsampling, retrieval, fusion, generation, judging, statistics |
| `src/lumbr/prompts/answer.json` | The generator prompt (v7); its SHA-256 is recorded in every run |
| `notebooks/` | Every notebook in run order, `NN_<owner>_<topic>.ipynb` (run in Google Colab) |
| `scripts/` | Rebuild the results tables, report figures, slide figures and architecture diagram |
| `results/` | Final results: retrieval, answers, significance, judge agreement, latency, and figures |
| `splits/` | The dev/test question IDs and the subsample's document IDs |
| `demo/` | The demo search service (`backend/`), its build scripts and content |
| `deploy/` | The demo server's setup: Lightsail script, nginx, systemd, IAM template |
| `docs/` | Passage schema, per-source data notes, Colab setup, and design notes for each component |
| `tests/` | Unit tests (run in GitHub Actions on every pull request) |

`4_Source_Code/demo_site/` holds the Lumbr files from the website repository: the React interface, the
API routes that call the search service and the LLM, the citation parser (a TypeScript port of the
Python one, checked against shared test cases) and their tests. It shows how the demo works but does
not build on its own, since the rest of the site is not included.

### Running the tests

```bash
cd 4_Source_Code/lumbr
pip install -e ".[dev,demo]"
pytest
```

No data, GPU or network are needed.

### Reproducing the study

The notebooks run in Google Colab against the team's shared Drive folder. `docs/COLAB_SETUP.md`
covers the setup, and the repository README's "Reproducing the study" table gives the order and what
each stage writes. In short: notebooks 00–06 prepare the data and splits; 07–15 build and evaluate the
retrievers and fine-tune R4; 16–21 tune the generator on dev and make the test runs; 22–25 judge,
hand-score, test significance and measure latency. The scripts in `scripts/` then rebuild every table
and figure in `results/` on a CPU.

## Data

The full working data is about 20 GB and is not in this archive:

| What | Size |
|---|---|
| Benchmark source data | 2.5 GB |
| Passages (772,960) and other processed files | 4.0 GB |
| Indexes: BM25 1.2 GB, R2 3.6 GB, R3 4.0 GB, R4 1.3 GB | 10.1 GB |
| Synthetic training questions and hard negatives | 0.4 GB |
| Fine-tuned R4 model and checkpoints | 3.1 GB |
| Every run's retrieved IDs, answers and judge verdicts | 43 MB |

The benchmark itself is public on Hugging Face (link above), and the notebooks download it and rebuild
everything else. The team's copy is in a shared Google Drive folder, available on request.

The archive includes a sample: `5_Prototype/sample_data/sample_passages.jsonl`, 5,233 passages from
1,000 documents, in the same format as the full passage file (see `docs/SCHEMA.md`). The final results
(`results/`) and every judge verdict (`results/judgements.jsonl`) are included in full.

## Requirements and credentials

Python 3.10 or newer (3.11 or newer for the demo service, which needs onnxruntime 1.32). The package keeps heavy dependencies in optional extras (`pyproject.toml`), so
each stage installs only what it needs. Notebooks that encode with R3, fine-tune R4, rerank or run
the generator need a GPU (Colab; all test runs and latency measurements used an L4).

The archive contains no keys or tokens. The services that need them read them from environment
variables or Colab Secrets: a Hugging Face token for private uploads, an LLM API key for the demo's
generator, and an Anthropic API key for the judge.
