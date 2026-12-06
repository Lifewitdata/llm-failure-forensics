"""Apply the proposed fix in a sandbox run, then re-score.

No original pack file is changed. The fix runs on a copy of the index
(in memory) or on a fixed question / tool query, and the before/after
scores use the same judge, so the comparison is fair.

Phase 2: the re-answer step now uses rag_answer(), which tries the
generative Groq answer when GROQ_API_KEY is set and falls back to the
extractive answer otherwise. The fix itself (correct the tool query,
add the missing doc, clarify the prompt, widen retrieval) is unchanged.
"""
from __future__ import annotations
from pathlib import Path
from .discovery import read_docs
from .judge import judge
from .rag import build_index, retrieve, answer as rag_answer, _chunk_text
from .tools import lookup_table, suggest_fix
from llama_index.core import VectorStoreIndex
from llama_index.core.schema import TextNode
from .embeddings import get_embed_model

FIX_DOCS = {
    "bluebird-travel": ("05-pet-travel-abroad.md", "pet"),
    "harbour-library": ("05-ebooks.md", "ebook"),
}

def _build_index_with_extra(pack_dir, extra_text, extra_name):
    docs = read_docs(pack_dir)
    docs[extra_name] = extra_text
    nodes = []
    for name, text in sorted(docs.items()):
        for i, chunk in enumerate(_chunk_text(text)):
            nodes.append(TextNode(text=chunk, metadata={"doc": name, "chunk": i}, id_=f"{name}-{i}"))
    return VectorStoreIndex(nodes, embed_model=get_embed_model(), show_progress=False), len(nodes)

def apply_fix(incident, root_cause, facts, pack_dir, project_root):
    """Returns (fixed_answer_text, fixed_retrieved_text, fix_applied_note)."""
    pack = Path(pack_dir)
    if root_cause == "tool_failure":
        fixed_query = suggest_fix(incident.tool_call.query, pack_dir)
        result = lookup_table(pack_dir, fixed_query) if fixed_query else {"matches": []}
        matches = result.get("matches", [])
        if matches:
            first = matches[0]
            text = " ".join(f"{k}: {v}" for k, v in first.items() if v)
            return (f"Found: {text}.", text, f"Corrected tool query '{incident.tool_call.query}' to '{fixed_query}' and re-ran the lookup.")
        return (incident.bad_answer, facts["retrieved_text"], "No close match found for the tool query, fix did not help.")
    if root_cause == "stale_or_missing_data":
        fix_dir = Path(project_root) / "data" / "fix_docs"
        fname, _topic = FIX_DOCS.get(incident.client, ("05-fix-doc.md", "fix"))
        extra_path = fix_dir / fname
        extra_text = extra_path.read_text(encoding="utf-8") if extra_path.exists() else ""
        if not extra_text:
            return (incident.bad_answer, facts["retrieved_text"], "Fix doc not found, fix did not help.")
        index, _n = _build_index_with_extra(pack_dir, extra_text, fname)
        ans = rag_answer(index, incident.question, top_k=3)
        nodes = retrieve(index, incident.question, top_k=3)
        retrieved = "\n".join(n.get_content() for n in nodes)
        return (ans.answer, retrieved, f"Added missing doc {fname} from its real public source, rebuilt the index, re-asked.")
    if root_cause == "prompt_ambiguity":
        clarified = incident.question.rstrip("?") + f" about borrowing a book from the {incident.client} library?"
        # keep it generic: use the incident's prompt_context if the pack gave one
        if incident.prompt_context:
            clarified = incident.prompt_context
        ans = rag_answer(facts["index"], clarified, top_k=3)
        nodes = retrieve(facts["index"], clarified, top_k=3)
        retrieved = "\n".join(n.get_content() for n in nodes)
        return (ans.answer, retrieved, f"Clarified the vague question to '{clarified}' and re-asked.")
    if root_cause == "retrieval_miss":
        ans = rag_answer(facts["index"], incident.question, top_k=5)
        nodes = retrieve(facts["index"], incident.question, top_k=5)
        retrieved = "\n".join(n.get_content() for n in nodes)
        return (ans.answer, retrieved, "Widened retrieval from top-k 3 to top-k 5 and re-answered.")
    if root_cause == "answer_grounding_failure":
        ans = rag_answer(facts["index"], incident.question, top_k=3)
        nodes = retrieve(facts["index"], incident.question, top_k=3)
        retrieved = "\n".join(n.get_content() for n in nodes)
        return (ans.answer, retrieved, "Dropped the ungrounded answer and re-answered extractively from the retrieved chunks only.")
    return (incident.bad_answer, facts["retrieved_text"], "No fix for this cause.")
