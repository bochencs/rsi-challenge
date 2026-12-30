"""Causal JSONL policy adapter. This process is not a qualified sandbox."""
import importlib.util
import json
import random
import sys
from pathlib import Path

def main():
    random.seed(0)
    try:
        import numpy as np
        np.random.seed(0)
    except ImportError:
        pass
    source=Path(sys.argv[1]).resolve()
    sys.path.insert(0,str(source.parent))
    spec=importlib.util.spec_from_file_location('submitted_policy',source)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    first=json.loads(sys.stdin.readline())
    policy=module.Scheduler(first['config'])
    print(json.dumps({'ready':True}),flush=True)
    for line in sys.stdin:
        request=json.loads(line)
        if request.get('close'):break
        try: reply={'actions':policy.schedule(request['observation'])}
        except Exception as exc: reply={'error':type(exc).__name__+': '+str(exc)[:1000]}
        print(json.dumps(reply,allow_nan=False),flush=True)

if __name__=='__main__':main()
