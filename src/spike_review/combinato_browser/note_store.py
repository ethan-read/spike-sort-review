"""Versioned note persistence independent of Qt; existing file identities are retained."""

import hashlib
import json
import os
from pathlib import Path
import tempfile


class NoteStore:
    def __init__(self, directory):
        self.directory = Path(directory)
        self.pending = {}

    def path(self, key):
        sortdir, group_id = key
        digest = hashlib.sha256((sortdir + ":" + str(group_id)).encode()).hexdigest()
        return self.directory / (digest + ".json")

    def load(self, key):
        payload = self.pending.get(key)
        path = self.path(key)
        if payload is None and path.exists():
            payload = json.loads(path.read_text(encoding="utf-8"))
        if payload is None:
            return None
        if (
            not isinstance(payload, dict)
            or payload.get("version") != 1
            or payload.get("sortdir") != key[0]
            or payload.get("group_id") != key[1]
            or payload.get("confidence", "undecided") not in ("undecided", "high", "low")
            or not isinstance(payload.get("text"), str)
            or not isinstance(payload.get("classes_at_note_creation", []), list)
            or any(not isinstance(cid, int) for cid in payload.get("classes_at_note_creation", []))
        ):
            raise ValueError("Unexpected note format or group identity")
        return payload

    def stage(self, key, classes, text, confidence=None, event_digest=None):
        self.pending[key] = dict(
            version=1,
            sortdir=key[0],
            group_id=key[1],
            classes_at_note_creation=list(classes),
            text=text,
        )
        if event_digest is not None:
            self.pending[key]["event_digest"] = event_digest
        if confidence is not None:
            self.pending[key]["confidence"] = confidence

    def flush(self):
        """Return per-note errors, retaining failed payloads for a later retry."""
        errors = {}
        for key, payload in list(self.pending.items()):
            temporary = None
            try:
                path = self.path(key)
                path.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(
                    "w", encoding="utf-8", dir=path.parent, delete=False
                ) as out:
                    temporary = out.name
                    json.dump(payload, out, ensure_ascii=False, indent=2)
                    out.flush()
                    os.fsync(out.fileno())
                os.replace(temporary, path)
                del self.pending[key]
            except (OSError, ValueError) as exc:
                errors[key] = exc
            finally:
                if temporary is not None:
                    try:
                        os.unlink(temporary)
                    except OSError:
                        pass
        return errors
