"""Shared Pydantic models. Every step agrees on these shapes."""
from __future__ import annotations
from pydantic import BaseModel, Field

class Citation(BaseModel):
    doc: str
    score: float

class Answer(BaseModel):
    answer: str
    citations: list[Citation]
    used_fallback: bool = False
    question: str = ""

class Ticket(BaseModel):
    ticket_id: str
    client: str
    category: str
    priority: str = Field(pattern="^(low|medium|high)$")
    summary: str = Field(min_length=3, max_length=500)
    status: str = "open"

class ToolCall(BaseModel):
    tool: str = "lookup_table"
    query: str
    result: str = ""
    ok: bool = True
    matches: int = 0

class Incident(BaseModel):
    incident_id: str
    client: str
    question: str
    bad_answer: str
    expected_doc: str = ""  # ground truth for the check file; the diagnoser never reads this field
    expected_root_cause: str = ""
    tool_call: ToolCall | None = None
    prompt_context: str = ""
    retrieval_top_k: int = 3

class Evidence(BaseModel):
    retrieved_docs: list[str]
    top_score: float = 0.0
    expected_doc_retrieved: bool = False
    question_word_count: int = 0
    question_content_words: int = 0
    tool_ok: bool = True
    tool_matches: int = 0
    faithfulness_before: float = 0.0
    relevance_before: float = 0.0
    notes: list[str] = []

class ProposedFix(BaseModel):
    fix_type: str
    description: str
    change: str

class Scores(BaseModel):
    faithfulness: float
    relevance: float

class IncidentReport(BaseModel):
    incident_id: str
    client: str
    question: str
    bad_answer: str
    root_cause: str
    evidence: Evidence
    proposed_fix: ProposedFix
    fix_applied: str = ""
    scores_before: Scores
    scores_after: Scores
    status: str = "not_fixed"  # fixed | partially_fixed | not_fixed
    diagnosis_matched_expected: bool = False
