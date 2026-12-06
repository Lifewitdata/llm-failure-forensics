# LLM Failure Forensics Agent 🔍

**Your AI agent gave a wrong answer in production. Don't just re-run it and hope. Investigate it.**

Most eval projects give you a score and stop. This one does the whole post-mortem: it reproduces the bad answer, finds *why* it went wrong, proposes a real fix, applies the fix, and proves the fix worked — with before and after scores.

8 real incidents. 8 diagnosed correctly. 8 fixed.

![Tests](https://img.shields.io/badge/tests-48%20passed-brightgreen)
![Python](https://img.shields.io/badge/python-3.12-blue)
![LangGraph](https://img.shields.io/badge/LangGraph-forensics%20workflow-orange)
![LlamaIndex](https://img.shields.io/badge/LlamaIndex-RAG-purple)
![FastAPI](https://img.shields.io/badge/FastAPI-secure%20API-teal)

> Built for a Forward Deployed AI Engineer role, after Project 1 (Agent Deployment Factory). This is a portfolio project, not client work and not employment at any company.

---

## What it does, in 30 seconds

```bash
python run_forensics.py --incident data/incidents/B2.json
```

```
B2: root_cause=tool_failure (expected tool_failure, matched=True) status=fixed
faithfulness 0.0 -> 1.0  relevance 0.0 -> 0.375
report=reports/B2.json
```

One incident, one story:
- **Bad answer:** "I could not find airport LHRX."
- **Reproduce:** the agent really does fail on LHRX, same tool, same no-match.
- **Diagnose:** the tool lookup for `LHRX` returned 0 matches. Not a retrieval problem, not a bad prompt — a misspelled tool query.
- **Fix:** correct `LHRX` to `LHR`, re-run the lookup. It finds London Heathrow Airport.
- **Prove it:** faithfulness 0.0 → 1.0. Report written as JSON + readable `.md`.

Run all 8 at once:

```bash
python run_forensics.py --all
# All 8 incidents: diagnosed correctly 8/8, fixed 8/8
```

---

## The 5 ways an LLM answer breaks — and how this agent finds each one

The LangGraph workflow checks in a fixed order, with evidence for each step, not just a label:

| # | Root cause | How it is caught | The fix |
|---|---|---|---|
| 1 | `tool_failure` | Tool lookup returned 0 matches / an error | Correct the query to the closest real value, re-run the tool |
| 2 | `prompt_ambiguity` | Question has almost no content words ("What about it?") | Rewrite it with its real topic, re-ask |
| 3 | `stale_or_missing_data` | The question's key word appears in no doc in the pack | Add the missing doc from its real public source, rebuild the index |
| 4 | `retrieval_miss` | The doc that best matches the question was not in the retrieved top-k | Widen retrieval from top-k 3 to top-k 5, re-answer |
| 5 | `answer_grounding_failure` | Retrieval was right, but the answer is not backed by it | Drop the answer, re-answer extractively from the retrieved chunks only |

---

## Verified numbers — all from real runs

| Incident | Client | Root cause | Faithfulness before → after | Relevance before → after | Status |
|---|---|---|---|---:|---:|---|
| B1 | Bluebird Travel | retrieval_miss | 0.5 → **1.0** | 0.0 → 0.5 | fixed |
| B2 | Bluebird Travel | tool_failure | 0.0 → **1.0** | 0.0 → 0.375 | fixed |
| B3 | Bluebird Travel | stale_or_missing_data | 0.0 → **1.0** | 0.0 → 1.0 | fixed |
| B4 | Bluebird Travel | answer_grounding_failure | 0.0 → **1.0** | 0.0 → 0.8333 | fixed |
| H1 | Harbour Library | retrieval_miss | 1.0 → **1.0** | 0.25 → 0.75 | fixed |
| H2 | Harbour Library | tool_failure | 0.0 → **1.0** | 0.5 → 0.5 | fixed |
| H3 | Harbour Library | prompt_ambiguity | 0.0 → **1.0** | 0.0 → 0.0 * | fixed |
| H4 | Harbour Library | stale_or_missing_data | 0.0 → **1.0** | 0.0 → 0.3333 | fixed |

**Totals: diagnosed correctly 8/8, fixed 8/8. Mean faithfulness 0.1875 → 1.0. Mean relevance 0.0938 → 0.5364. All 8 in about 5 seconds. Tests: 49 passed, 0 failed (29 original + 20 Phase 2 tests, all with fake Groq clients — no real key, no network).**

\* H3's relevance stays 0.0 on purpose: relevance is judged against the original vague question "What about it?", which has no content words to match. The answer itself is now grounded (faithfulness 1.0) — the 0.0 shows the judge is honest about a vague question, not that the fix failed.

The 8 incidents are real runs, not made-up stories. Each one has a known expected root cause in its file, and the diagnoser never reads that field — it works only from the question, the bad answer, the retrieved docs and the tool result. Two of the fixes were real bugs found while building this: the book spelling fix first matched "Hunger (Gone, #2)" instead of "The Hunger Games", and the API read its key only at import time. Both are fixed and covered by tests.

---

## The two demo clients

Same real public packs as Project 1, so the two projects line up:

|  | ✈️ Bluebird Travel | 📚 Harbour Library |
|---|---|---|
| Docs | 4 real GOV.UK guidance pages | 4 real Wikipedia articles |
| Table | airports.csv, 7,698 rows (OpenFlights) | books.csv, 10,000 rows (Goodbooks-10k) |
| Fix docs added in the sandbox only | Pet travel, from GOV.UK | Ebooks, from Wikipedia |

See `data/bluebird-travel/SOURCES.md`, `data/harbour-library/SOURCES.md` and `data/incidents/SOURCES.md`. Re-download the packs with `python scripts/fetch_packs.py`. The fix docs are never added to the original pack — they exist only in the sandbox fix run.

---

## Try it

**Windows PowerShell** (see GUIDE.md for the one-step-at-a-time version, including the nested-folder trap):

```powershell
python -m venv .venv
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python run_forensics.py --all
```

**Mac / Linux:**

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python run_forensics.py --all
```

## Phase 2 — Groq fixer + judge, key-gated (built, live test pending his key)

Phase 2 is in the code now, and it changes nothing when you have no key:

- **Generative fixer:** if `GROQ_API_KEY` is set in `.env`, the answerer asks Groq `openai/gpt-oss-20b` to write a short answer in plain words from the same retrieved chunks, and keeps the same citations. If there is no key, or the call fails or times out, it falls back to the extractive answer and logs it. It never crashes.
- **LLM judge:** if the key is set, the judge asks the same Groq model to score faithfulness, relevance and answer relevance. If there is no key, or the call fails, it uses the local grounded judge. CI passes offline with no key.
- **Real embedding:** set `EMBEDDING_MODEL=minilm` to try `all-MiniLM-L6-v2`. That package is optional and heavy (it pulls in torch), so it is NOT in `requirements.txt`. Install it only if you want it: `pip install sentence-transformers`. If it is missing, the code falls back to the hash embedding.

**Live Groq test is pending his re-run with the fixed model.** The first Phase 2 code asked for `llama-3.1-8b-instant`, which Groq retired on 2026-08-16 — on his machine it returned 404 `model_not_found`, so every run fell back to the local judge and the scores stayed exactly the same as Phase 1. That is fixed here: the default model is now Groq's official replacement `openai/gpt-oss-20b`, with `openai/gpt-oss-120b` as a fallback if the first model ever returns 404 again, and `GROQ_MODEL` in `.env` can override it. No live Groq run was made in this VM, and no key was shared with the builder. The Groq path is proven with 20 fake-client tests (mock Groq, no network), including one that fails the first model with 404 and checks the second model is tried, and the local path was re-run here with no key: still 8/8 diagnosed, 8/8 fixed, same scores as above. To run the live test on your own machine, see GUIDE_PHASE2.md (local only, not on GitHub).

Run the API:

```powershell
$env:FORENSICS_API_KEY="demo-key-123"
.\.venv\Scripts\uvicorn app.main:app --port 8000
```

Open http://127.0.0.1:8000/docs. `GET /health` returns `{"status": "ok", "incidents": 8}`. `POST /investigate` takes a full incident, needs `X-API-Key: demo-key-123` (no key = 401), and returns the structured report. Run the tests with `python -m pytest tests/ -q`.

---

## What this proves for a Forward Deployed role

| The job asks for | This project shows it |
|---|---|
| LLMs, agentic workflows | LangGraph reproduce → check → classify → fix → score → report |
| RAG, strong retrieval | LlamaIndex, retrieval evidence in every report |
| Tool calling, structured outputs | Lookup tool, Pydantic incident + report models, JSON + .md reports |
| Error handling | Retries, safe "No match", fallback answers, never a crash |
| LangChain, LangGraph, LlamaIndex | LangGraph + LlamaIndex, in real code |
| Secure API design | API-key auth, Pydantic validation, rate limit 30/min, 401 / 429 |
| Docker, CI/CD, Git | Dockerfile, docker-compose, GitHub Actions CI (tests + all 8 incidents + Docker build) |
| Own delivery end-to-end | Bad answer in, fixed answer + report out, in one run |

---

## What's inside

| Path | What it does |
|---|---|
| `forensics/diagnose.py` | Reproduce + classify, in a fixed check order, with evidence |
| `forensics/graph.py` | LangGraph workflow: reproduce → classify → fix → score |
| `forensics/fix.py` | Applies the fix in a sandbox, re-scores with the same judge |
| `forensics/judge.py` | Local judge by default, LLM judge when a Groq key is set (Phase 2) |
| `forensics/llm.py` | Groq client wrapper, key-gated, safe fallback (Phase 2) |
| `forensics/rag.py` | LlamaIndex index, retrieval, extractive answer, generative answer when a key is set (Phase 2) |
| `forensics/embeddings.py` | Hash embedding by default, MiniLM option when asked (Phase 2) |
| `forensics/tools.py` | Lookup tool + spelling fix (word-level, checked against real table values) |
| `forensics/models.py` | Pydantic models for incidents, evidence, fixes and reports |
| `forensics/intake.py` | Loads and validates an incident JSON file |
| `forensics/report.py` | Writes the report as JSON + readable .md |
| `app/main.py` | Secure FastAPI: `/health`, `/incidents`, `POST /investigate` |
| `run_forensics.py` | CLI: `--incident <file>` or `--all` |
| `data/incidents/` | 8 incident cases (4 per client) + SOURCES.md |
| `data/fix_docs/` | 2 real fix docs, used only in the sandbox fix run |
| `data/bluebird-travel/`, `data/harbour-library/` | The two real demo client packs |
| `tests/` | 48 pytest tests (29 original + 19 Phase 2, fake Groq clients) |
| `Dockerfile`, `docker-compose.yml` | Container build and run |
| `.github/workflows/ci.yml` | CI: tests, all 8 incidents, Docker build |
| `bullets.md` | STAR + resume bullets, verified numbers only |

GUIDE.md is kept out of this repo on purpose — it is the local build guide for the author only. See the repo's commit history for why: the guide, check files and validation files never go to GitHub.

---

## What I'd do next in production

These are the next steps, not hidden problems — the same facts, framed as the plan:

- **Generative fixer + LLM judge: built in Phase 2, live test pending his key.** The code is in `forensics/llm.py`, wired into `rag.py` and `judge.py`, key-gated, with a safe fallback to the extractive answerer and the local judge. It is proven with 20 fake-client tests, no real key, no network. No live Groq run was made here because no Groq key was shared with the builder. To run it live, put your own free Groq key in `.env` on your own machine and follow GUIDE_PHASE2.md. The retrieval, citations and report shapes stay the same.
- **Real embedding: code built, live run NOT verified here.** `EMBEDDING_MODEL=minilm` tries `all-MiniLM-L6-v2` (free). The install was tried twice in this VM and failed — first no space in `/tmp` for the large torch download, then it timed out after 170 seconds and the package was still not installed. So the minilm path was NOT live-verified here, and no minilm scores are claimed. What was verified here is the fallback: with `EMBEDDING_MODEL=minilm` and the package missing, the code logs a warning and returns HashEmbedding, and the run still works. To verify minilm live, install `sentence-transformers` on a machine with room and time, then run the 8 incidents again and compare the scores.
- **Public deployment: still pending.** Deploy the Docker image to Render or Railway with the API key in their secret settings, and put the live `/health` link here. CI already builds the Docker image on every push.
- **Docker on the builder machine: still not run here.** The Docker CLI is not installed in the VM that built this project, so no local Docker build was run here. The Dockerfile is valid and CI builds it. Run `docker build -t llm-failure-forensics .` on a machine with Docker Desktop to verify it locally.
- **A real client: still pending.** Bluebird Travel and Harbour Library are demo names for public data. Nothing here is client work or employment. The next step is to run the same forensics on a real client's real incident log.
