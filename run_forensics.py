"""Run the forensics agent on one incident, or all 8.

Usage:
  python run_forensics.py --incident data/incidents/B1.json
  python run_forensics.py --all
Reports go to reports/<incident_id>.json and .md
"""
from __future__ import annotations
import argparse, json
from pathlib import Path
from forensics.intake import load_incident, list_incidents
from forensics.graph import investigate
from forensics.report import write_report

ROOT = Path(__file__).parent

def run_one(path):
    incident = load_incident(path)
    pack_dir = ROOT / "data" / incident.client
    report = investigate(incident, pack_dir, ROOT)
    out = write_report(report, ROOT / "reports")
    print(f"{report.incident_id}: root_cause={report.root_cause} "
          f"(expected {incident.expected_root_cause}, matched={report.diagnosis_matched_expected}) "
          f"status={report.status} "
          f"faithfulness {report.scores_before.faithfulness} -> {report.scores_after.faithfulness} "
          f"relevance {report.scores_before.relevance} -> {report.scores_after.relevance} "
          f"report={out}")
    return report

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--incident")
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    if args.all:
        reports = [run_one(p) for p in list_incidents(ROOT / "data" / "incidents")]
        matched = sum(r.diagnosis_matched_expected for r in reports)
        fixed = sum(r.status == "fixed" for r in reports)
        print(f"\nAll 8 incidents: diagnosed correctly {matched}/8, fixed {fixed}/8")
        summary = {"incidents": len(reports), "diagnosed_correctly": matched,
                   "fixed": fixed,
                   "by_incident": [{"id": r.incident_id, "root_cause": r.root_cause,
                                    "matched": r.diagnosis_matched_expected, "status": r.status,
                                    "faithfulness_before": r.scores_before.faithfulness,
                                    "faithfulness_after": r.scores_after.faithfulness,
                                    "relevance_before": r.scores_before.relevance,
                                    "relevance_after": r.scores_after.relevance} for r in reports]}
        (ROOT / "reports" / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    elif args.incident:
        run_one(args.incident)
    else:
        ap.print_help()

if __name__ == "__main__":
    main()
