from pathlib import Path
import argparse,base64,json,sys
sys.path.insert(0,str(Path(__file__).resolve().parent / 'runtime'))
from forecast_boundary import evaluate
def main():
 p=argparse.ArgumentParser();p.add_argument('--candidate',default='/submission/candidate.py');p.add_argument('--data-dir',default='/data');p.add_argument('--split',choices=['dev','final'],default='final');p.add_argument('--output',default='/logs/verifier/result.json');a=p.parse_args()
 result=evaluate(a.candidate,a.data_dir,a.split)
 stderr=base64.b64decode(result.pop('_worker_stderr_b64',''))
 if a.output:
  target=Path(a.output);target.parent.mkdir(parents=True,exist_ok=True);target.write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
  target.with_suffix('.worker-stderr.txt').write_bytes(stderr)
  if True:(target.parent/'reward.json').write_text(json.dumps({'reward':result['reward']})+'\n')
 print(json.dumps(result,allow_nan=False));return 2 if result['reward'] is None else 0
if __name__=='__main__':raise SystemExit(main())
