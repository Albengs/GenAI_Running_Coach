import json
import time
import uuid
from datetime import datetime, timezone
from pathlib import Path

TRACE_FILE = Path(__file__).resolve().parent.parent / "traces" / "runs.jsonl"


class Trace:
    """Une exécution : étapes (appels LLM, outils), tokens, durée. Sauvegardée en une ligne JSONL."""

    def __init__(self, level, question):
        self.run = {
            "id": uuid.uuid4().hex,
            "ts": datetime.now(timezone.utc).isoformat(),
            "level": level,
            "question": question,
            "steps": [],
        }
        self._start = time.perf_counter()

    def add(self, kind, **data):
        self.run["steps"].append({"kind": kind, **data})

    def save(self, answer=None, error=None):
        steps = self.run["steps"]
        self.run.update(
            answer=answer,
            error=error,
            tokens_in=sum(s.get("tokens_in", 0) for s in steps),
            tokens_out=sum(s.get("tokens_out", 0) for s in steps),
            duration_s=round(time.perf_counter() - self._start, 3),
        )
        TRACE_FILE.parent.mkdir(exist_ok=True)
        with TRACE_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(self.run, ensure_ascii=False) + "\n")
        return self.run
