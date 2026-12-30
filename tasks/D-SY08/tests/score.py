from pathlib import Path
import argparse,json,sys
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from source_boundary import evaluate,load_science
CONFIG=load_science(HERE/'runtime/evaluate.py').CONFIG
def main():
    p=argparse.ArgumentParser();p.add_argument('--candidate',required=True);p.add_argument('--data',default=str(HERE/'data'/'final.json'));p.add_argument('--output',required=True);a=p.parse_args()
    result=evaluate(a.candidate,a.data,a.output,HERE/'runtime/evaluate.py')
    if True:
        target=Path(a.output).parent/'reward.json'
        if result['valid'] is not None:target.write_text(json.dumps({'reward':result['reward'] if result['valid'] else 0.})+'\n')
    print(json.dumps({k:result[k] for k in ['valid','reward','failure_category','elapsed_seconds']}))
    return 0 if result['valid'] else 2
if __name__=='__main__':raise SystemExit(main())
