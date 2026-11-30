#!/usr/bin/env bash
# Run the Lumbr search service locally over the sample data (macOS / Linux).
#   bash run_demo.sh
# First run: creates .venv, installs lumbr, builds artifacts/ (5-15 min). Later runs start at once.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="$(cd "$HERE/../4_Source_Code/lumbr" && pwd)"
PY="$HERE/.venv/bin/python"
ART="$HERE/artifacts"

if [ ! -x "$PY" ]; then
  BASE=""
  # onnxruntime 1.32 needs Python 3.11+
  for c in python3.12 python3.11 python3.13 python3 python; do
    if command -v "$c" >/dev/null && "$c" -c 'import sys; sys.exit(sys.version_info < (3, 11))'; then
      BASE="$c"; break
    fi
  done
  [ -n "$BASE" ] || { echo "Python 3.11 or newer is needed (https://www.python.org/downloads/)" >&2; exit 1; }
  echo "Creating the virtual environment with $BASE..."
  "$BASE" -m venv "$HERE/.venv"
  "$PY" -m pip install -q --disable-pip-version-check --upgrade pip
  echo "Installing lumbr and the demo service (a few minutes)..."
  "$PY" -m pip install -q --disable-pip-version-check -e "$SRC[demo,demo-build]" \
    || { rm -rf "$HERE/.venv"; echo "pip install failed" >&2; exit 1; }
fi

if [ ! -f "$ART/config.json" ]; then
  echo "Building the artifacts from the sample passages (5-15 minutes on a CPU)..."
  "$PY" "$SRC/demo/build/build_artifacts.py" --passages "$HERE/sample_data/sample_passages.jsonl" --out "$ART"
fi

# Separate step, so a run stopped here resumes without rebuilding. Reads the 100 dev questions
# (0.4 MB question file from Hugging Face) to set the similarity filter's threshold.
if "$PY" -c 'import json, sys; sys.exit(json.load(open(sys.argv[1]))["threshold"] is not None)' "$ART/config.json"; then
  echo "Picking the similarity threshold from the dev questions..."
  "$PY" "$SRC/demo/build/pick_threshold.py" --artifacts "$ART" --hf
fi

echo
echo "Lumbr search service on http://127.0.0.1:8787  (Ctrl+C to stop)"
echo "In another terminal:  .venv/bin/python ask.py \"your question\""
LUMBR_BACKEND_KEY=dev LUMBR_ARTIFACTS="$ART" \
  exec "$PY" -m uvicorn app.main:app --app-dir "$SRC/demo/backend" --host 127.0.0.1 --port 8787
