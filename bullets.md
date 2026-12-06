# LLM Failure Forensics Agent — STAR and resume bullets

All numbers below come from real runs in this project. Do not change the numbers.

## STAR

**Situation:** A production AI agent gave wrong answers, and an eval score alone did not say why. The team needed to know the root cause, fix it, and prove the fix worked.

**Task:** Build an agent that takes a bad production answer, reproduces it, diagnoses the root cause, applies a fix, and reports before and after scores.

**Action:** Built a LangGraph forensics agent in Python. It reproduces the bad answer against the same LlamaIndex index and tools, checks tool, prompt, data, retrieval and grounding in a fixed order with evidence, classifies the cause as one of 5 types, applies a concrete fix in a sandbox run, and re-scores with the same local judge. Added a secure FastAPI, Docker and GitHub Actions CI. Phase 2 added a key-gated Groq fixer and judge (openai/gpt-oss-20b, key in .env only, fallback to the local answerer and judge when there is no key) and a MiniLM embedding option, with 20 fake-client tests and no live key run yet.

**Result:** Ran 8 deliberately built incidents across 2 real client packs. Diagnosed correctly 8 out of 8, fixed 8 out of 8. Mean faithfulness rose from 0.1875 to 1.0, mean relevance from 0.0938 to 0.5364. Tests: 49 passed, 0 failed.

## Resume bullets (2 short quantified bullets)

- Built a LangGraph forensics agent that reproduced 8 bad production answers, diagnosed the root cause for all 8, and fixed all 8, lifting mean faithfulness from 0.19 to 1.0.
- Shipped the agent as a secure FastAPI with API key auth and rate limiting, plus Docker and GitHub Actions CI, with 49 tests passing and a structured JSON and markdown report for every incident.

## Project line for a resume (title line, tools first)

LLM Failure Forensics Agent — Python, LangGraph, LlamaIndex, Groq, FastAPI, Docker, GitHub Actions
