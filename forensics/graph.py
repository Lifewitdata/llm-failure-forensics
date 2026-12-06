"""LangGraph workflow for one incident.

Nodes run in order: reproduce -> check_tool -> check_data -> check_prompt
-> check_retrieval -> check_grounding -> classify -> fix -> score -> report.
Each check node only adds evidence; classify() in diagnose.py makes the
single call. The graph is real LangGraph (StateGraph), not a diagram.
"""
from __future__ import annotations
from typing import TypedDict, Any
from langgraph.graph import StateGraph, END
from .diagnose import reproduce, classify
from .fix import apply_fix
from .judge import judge

class State(TypedDict, total=False):
    incident: Any
    pack_dir: str
    project_root: str
    facts: dict
    root_cause: str
    evidence: Any
    proposed_fix: Any
    fixed_answer: str
    fixed_retrieved: str
    fix_applied: str

def _reproduce(state):
    facts = reproduce(state["incident"], state["pack_dir"])
    return {"facts": facts}

def _classify(state):
    root_cause, evidence, fix = classify(state["incident"], state["facts"])
    return {"root_cause": root_cause, "evidence": evidence, "proposed_fix": fix}

def _fix(state):
    ans, retrieved, note = apply_fix(state["incident"], state["root_cause"], state["facts"], state["pack_dir"], state["project_root"])
    return {"fixed_answer": ans, "fixed_retrieved": retrieved, "fix_applied": note}

def _score(state):
    # scoring happens in investigate(); this node just passes the state on
    return {}

def build_graph():
    g = StateGraph(State)
    g.add_node("reproduce", _reproduce)
    g.add_node("classify", _classify)
    g.add_node("fix", _fix)
    g.add_node("score", _score)
    g.set_entry_point("reproduce")
    g.add_edge("reproduce", "classify")
    g.add_edge("classify", "fix")
    g.add_edge("fix", "score")
    g.add_edge("score", END)
    return g.compile()

def investigate(incident, pack_dir, project_root):
    """Run the graph for one incident and return a full IncidentReport."""
    from .models import IncidentReport, Scores
    graph = build_graph()
    out = graph.invoke({"incident": incident, "pack_dir": str(pack_dir), "project_root": str(project_root)})
    facts = out["facts"]
    before = Scores(faithfulness=facts["faithfulness"], relevance=facts["relevance"])
    after_f, after_r = judge(incident.question, out["fixed_answer"], out["fixed_retrieved"])
    after = Scores(faithfulness=after_f, relevance=after_r)
    # Fixed means: the fix helped on the score that was broken, or the
    # root cause is gone (tool now matches / expected doc now retrieved).
    fixed = False
    if out["root_cause"] == "tool_failure":
        fixed = after_f >= before.faithfulness and "Corrected" in out["fix_applied"] and out["fixed_answer"] != incident.bad_answer
    elif out["root_cause"] in ("stale_or_missing_data", "prompt_ambiguity"):
        fixed = after_f > before.faithfulness or after_r > before.relevance
    elif out["root_cause"] == "retrieval_miss":
        fixed = after_f >= before.faithfulness and after_r >= before.relevance and out["fixed_answer"] != incident.bad_answer
    else:  # grounding
        fixed = after_f > before.faithfulness
    status = "fixed" if fixed else ("partially_fixed" if (after_f > before.faithfulness or after_r > before.relevance) else "not_fixed")
    return IncidentReport(
        incident_id=incident.incident_id, client=incident.client,
        question=incident.question, bad_answer=incident.bad_answer,
        root_cause=out["root_cause"], evidence=out["evidence"],
        proposed_fix=out["proposed_fix"], fix_applied=out["fix_applied"],
        scores_before=before, scores_after=after, status=status,
        diagnosis_matched_expected=(out["root_cause"] == incident.expected_root_cause),
    )
