"""Secure FastAPI for the forensics agent.

POST /investigate takes a full incident, runs the LangGraph forensics,
and returns the structured report. GET /health and GET /incidents
need no key. /investigate needs X-API-Key from FORENSICS_API_KEY.
Key in env only, never in code. Rate limit 30/min per key.
"""
from __future__ import annotations
import logging, os, time
from pathlib import Path
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel
from forensics.intake import load_incident, list_incidents
from forensics.graph import investigate
from forensics.models import Incident, IncidentReport

logger = logging.getLogger("forensics.api")
ROOT = Path(__file__).parent.parent
# Read the key at request time, not at import time, so tests and
# restarts pick up a changed env var without re-importing the app.
def _api_key():
    return os.environ.get("FORENSICS_API_KEY", "demo-key-change-me")
RATE_LIMIT = int(os.environ.get("FORENSICS_RATE_LIMIT_PER_MINUTE", "30"))
_store: dict[str, list[float]] = {}
app = FastAPI(title="LLM Failure Forensics Agent")

def _check_auth(api_key):
    if not api_key or api_key != _api_key():
        raise HTTPException(status_code=401, detail="Missing or wrong API key.")
def _check_rate(api_key):
    now = time.time()
    hits = [t for t in _store.get(api_key, []) if t > now - 60]
    if len(hits) >= RATE_LIMIT:
        raise HTTPException(status_code=429, detail="Rate limit reached. Try again in a minute.")
    hits.append(now); _store[api_key] = hits

@app.get("/health")
def health():
    return {"status": "ok", "incidents": len(list_incidents(ROOT / "data" / "incidents")),
            "clients": ["bluebird-travel", "harbour-library"]}

@app.get("/incidents")
def incidents():
    return [{"incident_id": load_incident(p).incident_id,
             "client": load_incident(p).client,
             "question": load_incident(p).question,
             "expected_root_cause": load_incident(p).expected_root_cause}
            for p in list_incidents(ROOT / "data" / "incidents")]

@app.post("/investigate", response_model=IncidentReport)
def investigate_endpoint(body: Incident, x_api_key: str | None = Header(default=None)):
    _check_auth(x_api_key); _check_rate(x_api_key or "")
    pack_dir = ROOT / "data" / body.client
    if not pack_dir.is_dir():
        raise HTTPException(status_code=400, detail=f"Unknown client pack: {body.client}")
    return investigate(body, pack_dir, ROOT)
