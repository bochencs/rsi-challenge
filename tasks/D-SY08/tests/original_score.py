import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent/'runtime'))
from evaluate import evaluate

def main():
 p=argparse.ArgumentParser();p.add_argument('--candidate',default='/submission/candidate.py');p.add_argument('--data',default=str(Path(__file__).parent/'data/final.json'));p.add_argument('--output',default='/logs/verifier/result.json');a=p.parse_args()
 r=evaluate(a.candidate,a.data,a.output)
 (Path(a.output).parent/'reward.json').write_text(json.dumps({'reward':r['reward'],'valid':r['valid'],'isolated':False,'formal_reward_eligible':False})+'\n')
 print(json.dumps({k:r[k] for k in ['valid','reward','failure_category','elapsed_seconds']}))
 return 0 if r['valid'] else 2
if __name__=='__main__':sys.exit(main())
