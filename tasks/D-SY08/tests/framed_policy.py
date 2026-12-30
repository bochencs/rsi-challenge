"""Length framing around the byte-identical original JSONL policy worker."""
import io,json,os,struct,sys
from pathlib import Path
MAX_MESSAGE=8*1024*1024
HEADER=struct.Struct('!I')
class Input(io.TextIOBase):
    def __init__(self,raw):self.raw=raw
    def readline(self,*unused):
        header=self.raw.read(4)
        if not header:return ''
        if len(header)!=4:raise EOFError('frame header')
        size=HEADER.unpack(header)[0]
        if size>MAX_MESSAGE:raise ValueError('frame limit')
        chunks=[];remaining=size
        while remaining:
            chunk=self.raw.read(remaining)
            if not chunk:raise EOFError('frame body')
            chunks.append(chunk);remaining-=len(chunk)
        return b''.join(chunks).decode('utf-8')+'\n'
class Output(io.TextIOBase):
    def __init__(self,raw):self.raw=raw;self.pending=''
    def write(self,value):
        self.pending+=value
        if len(self.pending.encode('utf-8'))>MAX_MESSAGE:raise ValueError('frame limit')
        while '\n' in self.pending:
            line,self.pending=self.pending.split('\n',1);raw=line.encode('utf-8')
            self.raw.write(HEADER.pack(len(raw))+raw);self.raw.flush()
        return len(value)
    def flush(self):self.raw.flush()
def main(source=None):
    if source is None:source=json.loads(Path('/runner/entrypoint.json').read_text())['source']
    raw_in=sys.stdin.buffer;raw_out=os.fdopen(os.dup(1),'wb',buffering=0)
    sys.stdin=Input(raw_in);sys.stdout=Output(raw_out)
    sys.argv=['/runner/original-policy-worker.py',source]
    namespace={'__name__':'original_policy_worker'}
    exec(compile(ORIGINAL_SOURCE,'/runner/original-policy-worker.py','exec'),namespace)
    namespace['main']()

ORIGINAL_SOURCE='"""Causal JSONL policy adapter. This process is not a qualified sandbox."""\nimport importlib.util\nimport json\nimport random\nimport sys\nfrom pathlib import Path\n\ndef main():\n    random.seed(0)\n    try:\n        import numpy as np\n        np.random.seed(0)\n    except ImportError:\n        pass\n    source=Path(sys.argv[1]).resolve()\n    sys.path.insert(0,str(source.parent))\n    spec=importlib.util.spec_from_file_location(\'submitted_policy\',source)\n    module=importlib.util.module_from_spec(spec)\n    spec.loader.exec_module(module)\n    first=json.loads(sys.stdin.readline())\n    policy=module.Scheduler(first[\'config\'])\n    print(json.dumps({\'ready\':True}),flush=True)\n    for line in sys.stdin:\n        request=json.loads(line)\n        if request.get(\'close\'):break\n        try: reply={\'actions\':policy.schedule(request[\'observation\'])}\n        except Exception as exc: reply={\'error\':type(exc).__name__+\': \'+str(exc)[:1000]}\n        print(json.dumps(reply,allow_nan=False),flush=True)\n\nif __name__==\'__main__\':main()\n'
if __name__=="__main__":main()
