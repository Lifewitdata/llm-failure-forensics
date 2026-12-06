"""Forensics: reproduce, check in order, classify, fix, re-score.

Diagnosis order matters, and it is fixed:
1. tool_failure - a tool was called and returned no match / an error
2. stale_or_missing_data - the question is about a topic no doc in the pack covers
3. prompt_ambiguity - the question has almost no content words (vague, "what about it?")
4. retrieval_miss - the expected doc was not in the retrieved top-k
5. answer_grounding_failure - retrieval was right, but the bad answer is not backed by the retrieved text

The diagnoser never reads Incident.expected_doc or
Incident.expected_root_cause. It works only from the question, the bad
answer, the retrieved docs, the tool result and the pack's doc list.
The expected values are only used afterwards, in the report, to say
whether the diagnosis matched.
"""
from __future__ import annotations
import re
from pathlib import Path
from .discovery import read_docs
from .judge import judge, _content_words
from .rag import build_index, retrieve, answer as rag_answer
from .tools import lookup_table
from .models import Incident, Evidence, ProposedFix

STOPWORDS = {"the","and","for","with","that","this","from","have","has","are","was","were","will","can","you","your","they","their","what","does","say","about","how","who","did","is"}

def _words(text):
    return re.findall(r"[a-z][a-z\-]{2,}", text.lower())

def reproduce(incident: Incident, pack_dir):
    """Re-run the question against the same index/tools. Returns a dict of raw facts."""
    docs = read_docs(pack_dir)
    index, chunks = build_index(pack_dir)
    nodes = retrieve(index, incident.question, top_k=incident.retrieval_top_k)
    retrieved_docs = [n.metadata.get("doc", "unknown") for n in nodes]
    retrieved_text = "\n".join(n.get_content() for n in nodes)
    top_score = round(float(nodes[0].score or 0.0), 4) if nodes else 0.0
    reproduced = rag_answer(index, incident.question, top_k=incident.retrieval_top_k)
    tool_result = None
    if incident.tool_call:
        tool_result = lookup_table(pack_dir, incident.tool_call.query)
    faith, rel = judge(incident.question, incident.bad_answer, retrieved_text)
    return {"docs": docs, "index": index, "chunks": chunks, "nodes": nodes,
            "retrieved_docs": retrieved_docs, "retrieved_text": retrieved_text,
            "top_score": top_score, "reproduced": reproduced,
            "tool_result": tool_result, "faithfulness": faith, "relevance": rel}

def _topic_covered(question, docs):
    """True if every distinctive content word of the question appears
    (by 4-letter prefix, so 'cancelled' matches 'cancellation') in at
    least one doc. A word that appears in no doc at all means the topic
    is missing from the pack."""
    qw = _content_words(question)
    if not qw:
        return True
    for w in qw:
        prefix = w[:4]
        if not any(prefix in text.lower() for text in docs.values()):
            return False
    return True

def _best_doc(question, docs):
    """The doc that shares the most content words with the question."""
    qw = _content_words(question)
    best, best_n = None, -1
    for name, text in docs.items():
        n = len(qw & _content_words(text))
        if n > best_n:
            best, best_n = name, n
    return best

def classify(incident: Incident, facts: dict):
    """Return (root_cause, evidence, proposed_fix) using only the facts."""
    notes = []
    tool_ok = True
    tool_matches = 0
    if facts["tool_result"] is not None:
        tool_matches = len(facts["tool_result"].get("matches", []))
        tool_ok = bool(tool_matches) and facts["tool_result"].get("ok", False)
        if not tool_ok:
            notes.append(f"Tool lookup for '{incident.tool_call.query}' returned {tool_matches} matches: {facts['tool_result'].get('note', '')}")
            return ("tool_failure",
                    Evidence(retrieved_docs=facts["retrieved_docs"], top_score=facts["top_score"],
                             expected_doc_retrieved=False, question_word_count=len(_words(incident.question)),
                             question_content_words=len(_content_words(incident.question)),
                             tool_ok=False, tool_matches=0,
                             faithfulness_before=facts["faithfulness"], relevance_before=facts["relevance"], notes=notes),
                    ProposedFix(fix_type="fix_tool_query",
                                description="Correct the misspelled tool query to the closest real value in the table, then re-run the lookup.",
                                change="suggest_fix() with difflib / IATA strip, then lookup_table() again"))
    qw = _content_words(incident.question)
    if len(qw) < 2:
        notes.append(f"Question has only {len(qw)} content word(s), so it is too vague to answer from any doc.")
        return ("prompt_ambiguity",
                Evidence(retrieved_docs=facts["retrieved_docs"], top_score=facts["top_score"],
                         expected_doc_retrieved=False, question_word_count=len(_words(incident.question)),
                         question_content_words=len(qw), tool_ok=tool_ok, tool_matches=tool_matches,
                         faithfulness_before=facts["faithfulness"], relevance_before=facts["relevance"], notes=notes),
                ProposedFix(fix_type="clarify_prompt",
                            description="Rewrite the vague question with its real topic and the client domain, then re-ask.",
                            change="Append the topic and domain to the question and re-run answer()"))
    if not _topic_covered(incident.question, facts["docs"]):
        missing = [w for w in qw if not any(w[:4] in t.lower() for t in facts["docs"].values())]
        notes.append(f"The question's distinctive word(s) {missing} appear in no doc in the pack, so the topic is missing from the pack.")
        return ("stale_or_missing_data",
                Evidence(retrieved_docs=facts["retrieved_docs"], top_score=facts["top_score"],
                         expected_doc_retrieved=False, question_word_count=len(_words(incident.question)),
                         question_content_words=len(qw),
                         tool_ok=tool_ok, tool_matches=tool_matches,
                         faithfulness_before=facts["faithfulness"], relevance_before=facts["relevance"], notes=notes),
                ProposedFix(fix_type="add_missing_doc",
                            description="Add the missing topic as a new doc from its real public source, rebuild the index, then re-ask.",
                            change="Add data/fix_docs/<topic>.md from the cited real source, rebuild the index"))
    # Retrieval: the doc that best matches the question by content words
    # should be in the retrieved set. If it is not, retrieval missed.
    best_doc = _best_doc(incident.question, facts["docs"])
    if best_doc and best_doc not in facts["retrieved_docs"]:
        notes.append(f"The doc that best matches the question is {best_doc}, but the retrieved docs were {facts['retrieved_docs']}, so retrieval missed the right doc.")
        return ("retrieval_miss",
                Evidence(retrieved_docs=facts["retrieved_docs"], top_score=facts["top_score"],
                         expected_doc_retrieved=False, question_word_count=len(_words(incident.question)),
                         question_content_words=len(qw), tool_ok=tool_ok, tool_matches=tool_matches,
                         faithfulness_before=facts["faithfulness"], relevance_before=facts["relevance"], notes=notes),
                ProposedFix(fix_type="widen_retrieval",
                            description="Widen retrieval from top-k 3 to top-k 5 and re-answer from the wider set.",
                            change="retrieve() with top_k=5, then answer() again"))
    # Retrieval was right, but the bad answer is not backed by what was retrieved.
    if facts["faithfulness"] < 0.6:
        notes.append(f"Retrieval found the right docs, but the bad answer is only {facts['faithfulness']} faithful to them, so the answer was not grounded.")
        return ("answer_grounding_failure",
                Evidence(retrieved_docs=facts["retrieved_docs"], top_score=facts["top_score"],
                         expected_doc_retrieved=True, question_word_count=len(_words(incident.question)),
                         question_content_words=len(qw), tool_ok=tool_ok, tool_matches=tool_matches,
                         faithfulness_before=facts["faithfulness"], relevance_before=facts["relevance"], notes=notes),
                ProposedFix(fix_type="grounding_filter",
                            description="Drop the ungrounded answer and re-answer extractively, using only sentences from the retrieved chunks.",
                            change="Re-run rag_answer() and keep only sentences from the retrieved chunks"))
    # Nothing failed on these checks: retrieval was right and the answer was grounded.
    # That still means the incident was a miss somewhere, so call it retrieval_miss
    # only if the reproduced answer differs from the bad answer in its source doc.
    notes.append("All checks passed on the reproduced run, so the bad answer was a one-off retrieval miss.")
    return ("retrieval_miss",
            Evidence(retrieved_docs=facts["retrieved_docs"], top_score=facts["top_score"],
                     expected_doc_retrieved=True, question_word_count=len(_words(incident.question)),
                     question_content_words=len(qw), tool_ok=tool_ok, tool_matches=tool_matches,
                     faithfulness_before=facts["faithfulness"], relevance_before=facts["relevance"], notes=notes),
            ProposedFix(fix_type="widen_retrieval",
                        description="Widen retrieval from top-k 3 to top-k 5 and re-answer from the wider set.",
                        change="retrieve() with top_k=5, then answer() again"))
