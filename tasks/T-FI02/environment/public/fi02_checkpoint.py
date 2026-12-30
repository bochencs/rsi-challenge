"""FI02 official-development capture with its unchanged full regular-file ABI.

No candidate import, array deserialization, scoring or hidden data access occurs
here. The identity matches FI02 FinalFactory, including numeric artifacts,
Unicode paths and any existing bytecode files. These public records are
observable provenance, not a trusted sandbox or proof against tampering.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import stat

try:  # The same file runs both as a public task helper and as a host reader.
    from .checkpoint_capture import CheckpointStore
except ImportError:
    from checkpoint_capture import CheckpointStore


ARTIFACT_VALIDATION_KIND = "fi02-complete-regular-file-manifest-v1"


def source_identity(root):
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("FI02 submission must be a regular directory")
    files = {}
    for current, directories, names in os.walk(root, followlinks=False):
        for name in directories:
            p = Path(current) / name
            if p.is_symlink() or not p.is_dir():
                raise ValueError("FI02 submission contains a symlink or special entry")
        for name in names:
            p = Path(current) / name
            if p.is_symlink() or not stat.S_ISREG(p.lstat().st_mode):
                raise ValueError("FI02 submission contains a symlink or special entry")
            digest, size = hashlib.sha256(), 0
            with p.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1048576), b""):
                    digest.update(chunk)
                    size += len(chunk)
            files[str(p.relative_to(root))] = {"sha256": digest.hexdigest(), "bytes": size}
    encoded = json.dumps(files, sort_keys=True, separators=(",", ":")).encode()
    return {"kind": "sorted-path-content-manifest-v1",
            "sha256": hashlib.sha256(encoded).hexdigest(),
            "regular_files": len(files), "files": files}


class FI02CheckpointStore(CheckpointStore):
    def __init__(self, root):
        super().__init__(root, task_id="FI02-v2")

    def identity(self, root):
        return source_identity(root)

    def begin(self, submission, *, kind="development", suite="dev"):
        source = Path(submission).resolve()
        if self.root.resolve().is_relative_to(source):
            raise ValueError("Capture output cannot be inside the submitted artifact")
        ticket = super().begin(submission, kind=kind, suite=suite)
        snapshot = Path(ticket["snapshot_dir"])
        # FinalFactory preserves empty directories and source executable bits.
        # They are not part of its file-content hash, but still affect execution.
        for current, directories, _ in os.walk(source, followlinks=False):
            for name in directories:
                (snapshot / Path(current).relative_to(source) / name).mkdir(parents=True, exist_ok=True)
        for name in ticket["source_identity"]["files"]:
            (snapshot / name).chmod(0o555 if (source / name).stat().st_mode & 0o111 else 0o444)
        if self.identity(snapshot) != ticket["source_identity"] or self.identity(submission) != ticket["source_identity"]:
            raise ValueError("FI02 submission changed during capture")
        return ticket
