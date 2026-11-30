# Demo website: the Lumbr files

These are the files of the "First Day at Redwood" demo, taken from the author's personal website
repository (a Next.js site). The rest of the site is not included, so this folder shows how the demo
works but does not build on its own. The demo runs at
https://johnchester.dev/projects/lumbr-enterprise-rag/demo.

| Path | What |
|---|---|
| `src/components/lumbr-demo/` | The interface: retro desktop, messenger, Lumbr chat window, citation popovers, phone layout |
| `src/app/api/lumbr/` | API routes: `ask` (search service, then the LLM), `doc` (a cited passage), `judge` (grades the player's reply), `warm` |
| `src/lib/lumbr-demo/server/` | Server code: calls to the search service and the LLM, rate and spend limits, the reply judge |
| `src/lib/lumbr-demo/citations.ts` | A TypeScript port of the study's answer parser, checked against `parse_cases.json` exported from the Python tests |
| `src/lib/lumbr-demo/` | Game logic: rounds, timing, grading, matching |
| `src/data/lumbr-demo/` | Questions, colleague messages, About text |
| `scripts/precompute-lumbr-answers.ts` | Caches answers to each colleague's first message |
| `tests/lumbr-demo/` | Vitest tests for all of the above |

The search service it calls is `demo/backend/` in the source code (`../lumbr/`), served from an AWS
Lightsail server set up by `deploy/lightsail/setup.sh`.
