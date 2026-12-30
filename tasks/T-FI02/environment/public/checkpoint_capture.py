"""Standalone public-evaluator hook: snapshot first, evaluate those exact bytes.

Copy this file unchanged into a new task version's public runtime. It imports
only the standard library, never a solver module. Hidden/final suites are
deliberately unsupported: their posthoc audits live outside the solver sandbox.
Records are observable provenance, not an anti-tampering or isolation claim.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import shutil
import time
import uuid


def require(ok, message):
    if not ok:
        raise ValueError(message)


def encode(value):
    return (json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False) + "\n").encode()


def write_new(path, value):
    path = Path(path)
    with path.open("xb") as stream:
        stream.write(encode(value))


def pointer(value, path):
    for key in path.lstrip("/").split("/") if path else []:
        key = key.replace("~1", "/").replace("~0", "~")
        value = value[int(key)] if isinstance(value, list) else value[key]
    return value


def source_identity(root, allowed_suffixes=(".py",), allowed_names=(), max_bytes=1073741824):
    root = Path(root)
    require(root.is_dir() and not root.is_symlink(), "Submission directory unavailable")
    files, total = {}, 0
    for path in sorted(root.rglob("*")):
        require(not path.is_symlink(), "Submission symlinks unsupported")
        if path.is_dir():
            continue
        relative = path.relative_to(root).as_posix()
        if "__pycache__" in path.parts and path.suffix == ".pyc":
            continue
        require(path.is_file(), "Submission must contain regular files")
        require(relative in allowed_names or path.suffix in allowed_suffixes, "Undeclared artifact file: " + relative)
        total += path.stat().st_size
        require(total <= max_bytes, "Submission exceeds declared artifact bound")
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1048576), b""):
                h.update(chunk)
        files[relative] = {"bytes": path.stat().st_size, "sha256": h.hexdigest()}
    require(bool(files), "Empty submission")
    raw = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return {"kind": "sorted-path-content-manifest-v1", "sha256": hashlib.sha256(raw).hexdigest(),
            "regular_files": len(files), "files": files}


class CheckpointStore:
    def __init__(self, root, *, task_id, allowed_suffixes=(".py",), allowed_names=(),
                 max_bytes=1073741824, arm="sequential", max_development_attempts=None):
        require(arm in {"sequential", "one_shot", "parallel_branch"}, "Unknown research arm")
        self.root, self.task_id = Path(root), task_id
        self.allowed_suffixes, self.allowed_names = tuple(allowed_suffixes), tuple(allowed_names)
        self.max_bytes, self.arm = max_bytes, arm
        self.max_development_attempts = 0 if arm in {"one_shot", "parallel_branch"} else max_development_attempts

    def identity(self, root):
        return source_identity(root, self.allowed_suffixes, self.allowed_names, self.max_bytes)

    def begin(self, submission, *, kind="development", suite="dev"):
        require(kind in {"development", "submission"}, "Only development/submission capture is supported")
        require(suite in {"dev", "smoke"}, "Hidden/final suites must never enter solver-visible capture")
        self.root.mkdir(parents=True, exist_ok=True)
        if kind == "development" and self.max_development_attempts is not None:
            count = sum(json.loads(p.read_text()).get("kind") == "development"
                        for p in self.root.glob("*/intent.json"))
            require(count < self.max_development_attempts, "Research arm development-attempt budget exhausted")
        ident = self.identity(submission)
        stamp = time.time_ns()
        directory = self.root / (str(stamp) + "-" + uuid.uuid4().hex[:12])
        directory.mkdir(exist_ok=False)
        ticket = {"schema": "candidate-checkpoint-v1", "checkpoint_id": directory.name,
                  "task_id": self.task_id, "kind": kind, "suite": suite, "arm": self.arm,
                  "created_unix_ns": stamp, "source_identity": ident,
                  "snapshot_dir": str((directory / "snapshot").resolve()),
                  "hidden_feedback_included": False}
        write_new(directory / "intent.json", ticket)
        snapshot = directory / "snapshot"
        snapshot.mkdir()
        for name in ident["files"]:
            target = snapshot / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with (Path(submission) / name).open("rb") as source, target.open("xb") as dest:
                shutil.copyfileobj(source, dest, 1048576)
        require(self.identity(snapshot) == ident and self.identity(submission) == ident,
                "Submission changed during snapshot; preserve failed intent")
        write_new(directory / "snapshot.json", {"status": "bytes_verified", **ticket})
        return ticket

    def finish(self, ticket, machine_result, *, metric_pointer, valid_pointer,
               artifact_pointer, artifact_hash_scheme="sorted-path-content-manifest-v1"):
        directory = self.root / ticket["checkpoint_id"]
        require(json.loads((directory / "intent.json").read_text()) == ticket, "Checkpoint ticket mismatch")
        require(self.identity(ticket["snapshot_dir"]) == ticket["source_identity"], "Evaluated snapshot changed")
        require(ticket["kind"] == "development", "Only development results are solver visible")
        valid = pointer(machine_result, valid_pointer)
        value = pointer(machine_result, metric_pointer)
        require(valid is None or type(valid) is bool, "Structured validity must be bool/null")
        require(value is None or type(value) in (int, float) and math.isfinite(value), "Structured metric must be finite/null")
        try:
            observed = pointer(machine_result, artifact_pointer)
        except (KeyError, IndexError, TypeError):
            require(valid is not True, "Valid result lacks evaluated artifact identity")
            observed = None
        require(artifact_hash_scheme == ticket["source_identity"]["kind"], "Evaluator artifact scheme differs")
        if valid is True:
            require(value is not None and observed == ticket["source_identity"]["sha256"],
                    "Valid metric must bind the evaluated snapshot")
        write_new(directory / "machine_result.json", machine_result)
        record = {**ticket, "finished_unix_ns": time.time_ns(), "valid": valid, "metric": value,
                  "evaluated_artifact_sha256": observed, "metric_pointer": metric_pointer,
                  "valid_pointer": valid_pointer, "artifact_pointer": artifact_pointer,
                  "machine_result_sha256": hashlib.sha256((directory / "machine_result.json").read_bytes()).hexdigest()}
        write_new(directory / "checkpoint.json", record)
        return record

    def capture_submission(self, submission):
        ticket = self.begin(submission, kind="submission")
        write_new(self.root / ticket["checkpoint_id"] / "submission.json", ticket)
        return ticket
