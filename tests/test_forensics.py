"""Tests for the forensics agent. All numbers here are checked against real runs."""
from pathlib import Path
import json
import pytest
from fastapi.testclient import TestClient
from forensics.intake import load_incident, list_incidents
from forensics.diagnose import reproduce, classify
from forensics.graph import investigate
from forensics.judge import judge
from forensics.tools import lookup_table, suggest_fix
from forensics.rag import build_index, retrieve

ROOT = Path(__file__).parent.parent
INC = ROOT / "data" / "incidents"

def pack(client):
    return ROOT / "data" / client

def test_eight_incidents_exist():
    files = list_incidents(INC)
    assert len(files) == 8
    ids = {load_incident(p).incident_id for p in files}
    assert ids == {"B1","B2","B3","B4","H1","H2","H3","H4"}

def test_incidents_cover_all_five_causes():
    causes = {load_incident(p).expected_root_cause for p in list_incidents(INC)}
    assert causes == {"retrieval_miss","tool_failure","stale_or_missing_data","prompt_ambiguity","answer_grounding_failure"}

def test_judge_fallback_is_zero():
    assert judge("What is X?", "I could not find that in the client documents.", "some text") == (0.0, 0.0)

def test_judge_grounded_is_one():
    text = "A public library is a library accessible by the general public."
    assert judge("What is a public library?", text, text)[0] == 1.0

def test_lookup_lhr():
    r = lookup_table(pack("bluebird-travel"), "LHR")
    assert r["matches"] and "Heathrow" in str(r["matches"])

def test_lookup_no_match_is_safe():
    r = lookup_table(pack("bluebird-travel"), "LHRX")
    assert r["matches"] == [] and "No match" in r["note"]

def test_suggest_fix_lhrx():
    assert suggest_fix("LHRX", pack("bluebird-travel")) == "LHR"

def test_suggest_fix_hunger_ganes():
    fixed = suggest_fix("Hunger Ganes", pack("harbour-library"))
    assert "Hunger Games" in fixed

def test_reproduce_b1_retrieves_wrong_doc():
    inc = load_incident(INC / "B1.json")
    facts = reproduce(inc, pack("bluebird-travel"))
    assert "02-passenger-consumer-rights-eu.md" not in facts["retrieved_docs"]

@pytest.mark.parametrize("incident_id", ["B1","B2","B3","B4","H1","H2","H3","H4"])
def test_diagnosis_matches_expected(incident_id):
    inc = load_incident(INC / f"{incident_id}.json")
    facts = reproduce(inc, pack(inc.client))
    cause, _ev, _fix = classify(inc, facts)
    assert cause == inc.expected_root_cause, f"{incident_id}: got {cause}, expected {inc.expected_root_cause}"

@pytest.mark.parametrize("incident_id", ["B1","B2","B3","B4","H1","H2","H3","H4"])
def test_investigate_fixes_incident(incident_id):
    inc = load_incident(INC / f"{incident_id}.json")
    report = investigate(inc, pack(inc.client), ROOT)
    assert report.diagnosis_matched_expected is True
    assert report.status == "fixed"
    assert report.scores_after.faithfulness >= report.scores_before.faithfulness
    assert report.scores_after.faithfulness == 1.0

def test_all_eight_fixed():
    fixed = 0
    for p in list_incidents(INC):
        inc = load_incident(p)
        if investigate(inc, pack(inc.client), ROOT).status == "fixed":
            fixed += 1
    assert fixed == 8

def test_api_health():
    from app.main import app
    c = TestClient(app)
    r = c.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok" and r.json()["incidents"] == 8

def test_api_investigate_needs_key():
    from app.main import app
    c = TestClient(app)
    inc = json.loads((INC / "B1.json").read_text())
    r = c.post("/investigate", json=inc)
    assert r.status_code == 401

def test_api_investigate_with_key():
    import os
    os.environ["FORENSICS_API_KEY"] = "demo-key-123"
    from app.main import app
    c = TestClient(app)
    inc = json.loads((INC / "H3.json").read_text())
    r = c.post("/investigate", json=inc, headers={"X-API-Key": "demo-key-123"})
    assert r.status_code == 200
    assert r.json()["root_cause"] == "prompt_ambiguity"
    assert r.json()["status"] == "fixed"
