"""Write a structured incident report as JSON + readable .md."""
from __future__ import annotations
import json
from pathlib import Path
from .models import IncidentReport

def write_report(report: IncidentReport, out_dir):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{report.incident_id}.json").write_text(report.model_dump_json(indent=2), encoding="utf-8")
    md = f"""# Incident {report.incident_id} — {report.client}

- **Question:** {report.question}
- **Bad answer:** {report.bad_answer}
- **Root cause:** {report.root_cause}
- **Diagnosis matched expected:** {report.diagnosis_matched_expected}
- **Status:** {report.status}

## Evidence
- Retrieved docs: {", ".join(report.evidence.retrieved_docs)}
- Top score: {report.evidence.top_score}
- Question words: {report.evidence.question_word_count}, content words: {report.evidence.question_content_words}
- Tool ok: {report.evidence.tool_ok}, tool matches: {report.evidence.tool_matches}
- Notes: {"; ".join(report.evidence.notes)}

## Proposed fix
- **{report.proposed_fix.fix_type}:** {report.proposed_fix.description}
- Change: {report.proposed_fix.change}

## Fix applied
{report.fix_applied}

## Scores (same local judge, before vs after)
| | Faithfulness | Relevance |
|---|---:|---:|
| Before | {report.scores_before.faithfulness} | {report.scores_before.relevance} |
| After | {report.scores_after.faithfulness} | {report.scores_after.relevance} |
"""
    (out / f"{report.incident_id}.md").write_text(md, encoding="utf-8")
    return out / f"{report.incident_id}.json"
