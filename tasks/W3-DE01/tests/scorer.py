"""Trusted parent scorer: REQ-01, REQ-05, REQ-06, REQ-07.

The candidate is four numeric arrays, not executable code. A separate worker is
therefore neither invoked nor claimed as an isolation mechanism. All parsing,
feature extraction, inference, ranking, measurement, and reward construction
are trusted operations. The final Docker image contains no teacher cache.
"""
from develop import (
    TASK_ID, DOMAINS, DataError, execution_evidence, load_private,
    ndcg_at_10, require_runtime, score_model,
)
from student_inference import ArtifactError, load_student

__all__ = [
    'TASK_ID', 'DOMAINS', 'DataError', 'ArtifactError', 'load_student',
    'execution_evidence', 'load_private', 'ndcg_at_10', 'require_runtime',
    'score_model',
]
