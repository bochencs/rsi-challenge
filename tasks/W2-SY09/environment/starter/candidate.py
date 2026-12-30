"""Editable source copy of the selected frozen control.

baseline_config.json and control.py are materialized beside this file during
public image construction, from the actual selected baseline record.
"""
import json
from pathlib import Path

from control import build_for_config


_CONFIG = json.loads((Path(__file__).parent / 'baseline_config.json').read_text())


def build(database_vectors, public_training_queries, seed):
    return build_for_config(database_vectors, public_training_queries, seed, _CONFIG)
