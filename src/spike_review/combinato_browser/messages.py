"""Short, actionable descriptions for optional review inputs."""
from pathlib import Path


def input_error(error):
    if isinstance(error, FileNotFoundError) and error.filename:
        return f"Missing file {Path(error.filename).name}."
    if isinstance(error, PermissionError) and error.filename:
        return f"Check access permissions for {Path(error.filename).name}."
    return str(error).strip() or type(error).__name__


def trace_error(error):
    reason = input_error(error)
    if "No run metadata" in reason or "Missing file RUN.json" in reason:
        return "Missing RUN.json. Restore the run metadata for this sorting and retry."
    return f"{reason.rstrip('.')}. Check the cleaned trace and timing metadata for this run, then retry."
