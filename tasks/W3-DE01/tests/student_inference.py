"""Trusted data-only student interface: REQ-02, REQ-03, REQ-04.

The Docker build copies the public mathematical implementation into this
pristine verifier directory. No module is loaded from /submission or from the
agent workspace. Sharing this source enforces identical dev/final semantics.
"""
from develop import ArtifactError, SHAPES, encode, load_student, vectorizer

__all__ = ['ArtifactError', 'SHAPES', 'encode', 'load_student', 'vectorizer']
