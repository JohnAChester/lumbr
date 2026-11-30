# Running the Lumbr prototype

## Live demo

**https://johnchester.dev/projects/lumbr-enterprise-rag/demo** runs in any browser; nothing needs to
be installed. It serves the full system: setup B0 (BM25 + our fine-tuned R4, fused by RRF) over all
772,960 passages, with Qwen3.5-9B writing the answers. The search service's status is at
https://api.johnchester.dev/health.

## Local copy

The scripts here run the same search service on your machine over the 1,000-document sample in
`sample_data/`. The local copy differs from the live demo in two ways. It retrieves with the base
bge-base-en-v1.5 encoder (R2), because the fine-tuned R4 model and the full BM25 index are in the
team's 20 GB data folder, not this archive. It also searches the sample, so most of the benchmark's
questions have no answer in it.

**Needs:** Python 3.11 or newer (the scripts find it through the `py` launcher or on PATH), about 2 GB of disk, and internet access on the first run to install
packages and download the public encoder and question list from Hugging Face. No GPU, Java or
accounts are needed.

**Start it:**

```powershell
# Windows (PowerShell), from this folder
powershell -ExecutionPolicy Bypass -File run_demo.ps1
```

```bash
# macOS / Linux, from this folder
bash run_demo.sh
```

The first run creates a virtual environment in `.venv/`, installs the `lumbr` package from
`../4_Source_Code/lumbr`, then builds the artifacts in `artifacts/`: it embeds the 5,233 sample
passages, exports the encoder to ONNX and picks the similarity threshold. This takes 5–15 minutes on
a laptop CPU. Later runs skip straight to starting the service at http://127.0.0.1:8787.

**Ask it something** (in a second terminal, from this folder):

```bash
.venv/Scripts/python ask.py "Who volunteered to be the captain for the office summer softball team?"   # Windows
.venv/bin/python ask.py "Who volunteered to be the captain for the office summer softball team?"       # macOS / Linux
```

`ask.py` prints the five sources Lumbr would give the generator, with their scores. To get a written,
cited answer as well, point it at any OpenAI-compatible chat API serving Qwen3.5-9B (the study's
generator) before running it:

```bash
export LLM_BASE_URL=https://openrouter.ai/api/v1
export LLM_API_KEY=...            # your own key
export LLM_MODEL=qwen/qwen3.5-9b
```

The answer is parsed by the study's own parser, which maps the [n] citations back to documents and
detects abstentions.

**The service's API** (all but `/health` need the header `Authorization: Bearer dev`):

| Endpoint | Request | Response |
|---|---|---|
| `GET /health` | none | retriever, passage count, threshold, prompt hash |
| `POST /retrieve` | `{"query": "...", "k": 5}` | the top hits, their small-to-big sources, and the generator's chat messages |
| `POST /passages` | `{"ids": ["dsid_...#000"]}` | the passages' text |

More detail is in `../4_Source_Code/lumbr/demo/backend/README.md`. To build the full B0 service, see
notebook 19 and `deploy/README.md` in the source code.

## Sample data

`sample_data/sample_passages.jsonl` holds 5,233 passages from 1,000 benchmark documents, one JSON
object per line, in the same format as the study's full 772,960-passage file. The fields are
described in `../4_Source_Code/lumbr/docs/SCHEMA.md`. It was built by
`notebooks/02_john_chunk_sample.ipynb` from
[EnterpriseRAG-Bench](https://huggingface.co/datasets/onyx-dot-app/EnterpriseRAG-Bench), whose
documents are synthetic.
