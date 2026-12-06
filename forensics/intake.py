"""Intake: load and validate one incident JSON file."""
from __future__ import annotations
import json
from pathlib import Path
from .models import Incident

def load_incident(path):
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    return Incident(**data)

def list_incidents(incidents_dir):
    return sorted(Path(incidents_dir).glob("*.json"))
