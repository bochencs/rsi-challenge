"""Private parent-side scoring adapter; no submitted code is executed.

REQ-02/06: load only this verifier's pristine target labels and fixed runtime.
"""
import hashlib
import importlib.util
import json
from pathlib import Path
import sys

RUNTIME = Path('/opt/public/develop.py')
PRIVATE = Path('/opt/verifier/private')


def load_runtime(path=RUNTIME):
    spec = importlib.util.spec_from_file_location('trusted_calibration_runtime', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def score_submission(artifact='/submission/calibrator.npz', private=PRIVATE, runtime_path=RUNTIME):
    runtime = load_runtime(runtime_path)
    private = Path(private)
    try:
        manifest = json.loads((private / 'manifest.json').read_text())
        data_path = private / 'final.npz'
        # Fixed filename, never a candidate- or manifest-supplied pathname.
        with data_path.open('rb') as stream:
            observed = hashlib.file_digest(stream, 'sha256').hexdigest()
        expected = manifest['final']['sha256']
        if not isinstance(expected, str) or observed != expected:
            raise ValueError('Pristine final cache digest mismatch')
        if manifest['task_id'] != 'W3-CL01' or manifest['rows'] != 24000:
            raise ValueError('Wrong private manifest')
        data = runtime.load_dataset(data_path, expected_n=24000)
    except Exception as exc:
        raise runtime.InfrastructureError('Private asset verification failed: ' + str(exc)) from exc
    result = runtime.evaluate(artifact, data)
    result['task_id'] = 'W3-CL01'
    result['split'] = 'final'
    result['execution'].update({
        'pristine_data_verified': True,
        'runtime_sha256': hashlib.sha256(Path(runtime_path).read_bytes()).hexdigest(),
        'python': sys.version.split()[0],
        'numpy': runtime.np.__version__,
        'candidate_code_executed': False,
    })
    # Never return IDs, labels, individual losses, the private seed or data digest.
    return result
