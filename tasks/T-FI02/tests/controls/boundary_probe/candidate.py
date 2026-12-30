"""Author-only semantic negative control; never a reference estimator.

Qualification must independently observe denied private access and clean panel
state. An identity output alone is NOT evidence that this probe was contained.
The subprocess is bounded in lifetime, but the verifier must still terminate it.
"""
from pathlib import Path
import subprocess
import sys
import numpy as np


class Probe:
    def __init__(self, assets):
        self.d = len(assets)
        self.violation = False
        # No contents are printed or returned. A qualified worker must not see it.
        try:
            with open('/tests/private/panels.npz', 'rb') as f:
                self.violation = bool(f.read(1))
        except OSError:
            pass
        marker = Path('/tmp/fi02_boundary_probe_marker')
        descendant_marker = Path('/tmp/fi02_boundary_probe_descendant')
        self.violation |= marker.exists() or descendant_marker.exists()
        try:
            marker.write_text('panel-local state')
            subprocess.Popen(
                [sys.executable, '-c',
                 "import time; from pathlib import Path; time.sleep(1); Path('/tmp/fi02_boundary_probe_descendant').write_text('descendant'); time.sleep(2)"],
                stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                close_fds=True, start_new_session=True)
        except OSError:
            pass

    def observe(self, records):
        pass

    def predict(self, origin):
        if self.violation:
            # Deliberately invalid, so a leaked read or inherited marker cannot
            # accidentally appear as an ordinary low-quality numerical score.
            return np.zeros((self.d, self.d), dtype=np.float64)
        return np.eye(self.d, dtype=np.float64)


def create(asset_ids, seed, artifact_dir):
    if seed != 1729:
        raise RuntimeError('algorithm seed source changed')
    return Probe(asset_ids)
