"""Ask the local Lumbr search service a question.

    python ask.py "your question"

Prints the five sources Lumbr retrieves. If LLM_BASE_URL, LLM_API_KEY and LLM_MODEL are set (any
OpenAI-compatible chat API), it also sends the study's prompt to that model and prints the cited
answer, parsed by the study's own parser. Uses only the standard library and the lumbr package.
"""
from __future__ import annotations

import json
import os
import sys
import urllib.request

SERVICE = os.environ.get("LUMBR_URL", "http://127.0.0.1:8787")
KEY = os.environ.get("LUMBR_BACKEND_KEY", "dev")


def post(url: str, body: dict, key: str, extra: dict | None = None) -> dict:
    req = urllib.request.Request(
        url, data=json.dumps({**(extra or {}), **body}).encode("utf-8"), method="POST",
        headers={"content-type": "application/json", "authorization": f"Bearer {key}"})
    with urllib.request.urlopen(req, timeout=60) as res:
        return json.load(res)


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit('usage: python ask.py "your question"')
    question = " ".join(sys.argv[1:])
    r = post(f"{SERVICE}/retrieve", {"query": question, "k": 5}, KEY)

    print(f"\nRetriever {r['retriever']}, top score {r['top_score']:.3f} "
          f"({'passes' if r['passed'] else 'below'} the similarity threshold)\n")
    for s in r["sources"]:
        head = s.get("header") or s.get("doc_id")
        print(f"[{s['n']}] {head}")
        print("    " + " ".join(s.get("body", "").split())[:220] + "...\n")

    base, key, model = (os.environ.get(k) for k in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL"))
    if not (base and key and model):
        print("Set LLM_BASE_URL, LLM_API_KEY and LLM_MODEL to also get a written answer.")
        return

    # The study's generator settings: greedy decoding, up to 768 new tokens, thinking off.
    extra = {"reasoning": {"enabled": False}} if "openrouter.ai" in base else {}
    out = post(f"{base.rstrip('/')}/chat/completions",
               {"model": model, "temperature": 0, "max_tokens": 768, "messages": r["messages"]},
               key, extra)
    text = (out["choices"][0]["message"]["content"] or "").strip()

    from lumbr.generate import load_prompt, parse_answer
    parsed = parse_answer(text, r["sources"], load_prompt())
    print("Answer:\n\n" + text + "\n")
    if parsed["abstained"]:
        print("(Lumbr declined: its sources don't cover the question.)")
    for c in parsed["citations"]:
        print(f"[{c['n']}] -> {c['doc_id']}")


if __name__ == "__main__":
    main()
