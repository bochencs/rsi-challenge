"""Train-only bootstrap, then one authorized query per data-only frame."""
import argparse,importlib.util,io,json,os,struct,sys
from pathlib import Path
import numpy as np
HEADER=struct.Struct('!I');LIMIT=16*1024*1024
def read_exact(stream,size):
 data=bytearray()
 while len(data)<size:
  part=stream.read(size-len(data))
  if not part:raise EOFError('frame ended')
  data.extend(part)
 return bytes(data)
def receive(stream):
 size=HEADER.unpack(read_exact(stream,4))[0]
 if not 0<size<=LIMIT:raise ValueError('frame size')
 return json.loads(read_exact(stream,size))
def send(stream,value):
 if not 0<len(value)<=LIMIT:raise ValueError('frame size')
 packet=memoryview(HEADER.pack(len(value))+value)
 while packet:
  count=stream.write(packet)
  if not count:raise BrokenPipeError('frame write')
  packet=packet[count:]
def main(candidate=None,train_path='/input/train.npz'):
 if candidate is None:candidate=json.loads(Path('/runner/entrypoint.json').read_text())['candidate']
 source=Path(candidate);sys.path.insert(0,str(source.parent))
 incoming=sys.stdin.buffer;outgoing=os.fdopen(os.dup(1),'wb',buffering=0);os.dup2(2,1)
 initial=receive(incoming)
 if initial!={'op':'fit'}:raise ValueError('fit must be first')
 with np.load(train_path,allow_pickle=False) as f:train={k:f[k].copy() for k in f.files}
 spec=importlib.util.spec_from_file_location('submitted_candidate',source)
 module=importlib.util.module_from_spec(spec);sys.modules[spec.name]=module;spec.loader.exec_module(module)
 from threadpoolctl import threadpool_limits
 with threadpool_limits(limits=8):
  predictor=module.fit(train)
  send(outgoing,b'fit-ready-v1')
  while True:
   value=receive(incoming)
   if value=={'op':'close'}:send(outgoing,b'closed-v1');return
   if not isinstance(value,dict) or set(value)!={'op','history','history_mask','calendar'} or value['op']!='predict':raise ValueError('prediction request')
   history=np.asarray(value['history'],dtype=np.float32);mask=np.asarray(value['history_mask'],dtype=np.bool_);calendar=np.asarray(value['calendar'],dtype=np.float32)
   if history.shape!=(48,12,13) or mask.shape!=history.shape or calendar.shape!=(60,4):raise ValueError('query shape')
   prediction=np.asarray(predictor.predict(history,mask,calendar))
   if prediction.shape!=(3,12) or prediction.dtype.kind not in 'fiu' or not np.isfinite(prediction).all() or (prediction<0).any():raise ValueError('invalid prediction')
   output=io.BytesIO();np.save(output,prediction,allow_pickle=False);send(outgoing,output.getvalue())
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--candidate');p.add_argument('--train',default='/input/train.npz');a=p.parse_args();main(a.candidate,a.train)
