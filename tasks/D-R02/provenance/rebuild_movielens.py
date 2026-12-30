"""Construct chronological MovieLens research splits from the official pinned ZIP."""
from pathlib import Path
import json, hashlib, zipfile, argparse, urllib.request
import numpy as np

parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--source',type=Path)
parser.add_argument('--task-root',type=Path)
args=parser.parse_args()
ROOT = Path(__file__).resolve().parents[1]
raw = args.source or ROOT / 'assets/raw/ml-1m.zip'
if not raw.exists():
    raw.parent.mkdir(parents=True,exist_ok=True)
    urllib.request.urlretrieve('https://files.grouplens.org/datasets/movielens/ml-1m.zip',raw)
if hashlib.sha256(raw.read_bytes()).hexdigest() != 'a6898adb50b9ca05aa231689da44c217cb524e7ebd39d264c56e2832f2c54e20':
    raise ValueError('Wrong MovieLens archive')
with zipfile.ZipFile(raw) as z:
    rows = np.array([list(map(int, s.split('::'))) for s in z.read('ml-1m/ratings.dat').decode().splitlines()], dtype=np.int64)
    license_text = z.read('ml-1m/README').decode()
    movies = z.read('ml-1m/movies.dat').decode('latin1')
rows[:, 0] -= 1
times = np.sort(rows[:, 3])
t1, t2 = int(times[int(.70 * len(times))]), int(times[int(.85 * len(times))])
train = rows[rows[:, 3] < t1]
catalog = sorted(set(int(x) for x in train[:, 1]))
item_map = {x:i for i,x in enumerate(catalog)}
train = train[np.isin(train[:, 1], catalog)].copy()
train[:, 1] = [item_map[int(x)] for x in train[:, 1]]
train = train[np.lexsort((train[:, 1],train[:, 0],train[:, 3]))]
out = args.task_root or ROOT
for p in ['environment/data','environment/provenance','tests/data','tests/private']:
    (out/p).mkdir(parents=True,exist_ok=True)
np.save(out/'environment/data/train.npy',train)
np.save(out/'tests/data/train.npy',train)
metadata={'n_users':6040,'n_items':len(catalog),'train_rows':len(train),'cutoff_train':t1,'cutoff_dev':t2,
          'catalog_original_ids':catalog,'max_history':50,'score_metric':'ndcg@20','source_rows':len(rows)}
(out/'environment/data/metadata.json').write_text(json.dumps(metadata,indent=2))
(out/'tests/data/metadata.json').write_text(json.dumps(metadata,indent=2))
(out/'environment/provenance/MovieLens-README.txt').write_text(license_text)
summary={}
for name, lo, hi, dest in [('dev',t1,t2,out/'environment/data/dev.jsonl'),('final',t2,2**63-1,out/'tests/private/final.jsonl')]:
    queries=[]
    for u in range(6040):
        own=rows[rows[:,0]==u]
        possible=own[(own[:,3]>=lo)&(own[:,3]<hi)&(own[:,2]>=4)&np.isin(own[:,1],catalog)]
        for timestamp in sorted(set(possible[:,3].tolist())):
            past=own[own[:,3]<timestamp]
            seen=set(int(i) for i in past[:,1] if int(i) in item_map)
            relevant=sorted({item_map[int(i)] for i in possible[possible[:,3]==timestamp,1] if int(i) not in seen})
            if not relevant or len(past)==0: continue
            past=past[np.isin(past[:,1],catalog)]
            if len(past)==0: continue
            past=past[np.lexsort((past[:,1],past[:,3]))][-50:]
            queries.append({'user':u,'timestamp':int(timestamp),'history':[[item_map[int(i)],int(r),int(t)] for _,i,r,t in past],
                            'excluded':sorted(item_map[i] for i in seen),'relevant':relevant})
            break
    dest.write_text(''.join(json.dumps(q,separators=(',',':'))+'\n' for q in queries))
    summary[name]={'queries':len(queries),'relevant_items':sum(len(q['relevant']) for q in queries),'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()}
manifest={'source_url':'https://files.grouplens.org/datasets/movielens/ml-1m.zip','source_sha256':hashlib.sha256(raw.read_bytes()).hexdigest(),
          'data_license':'Research use with redistribution restriction; source README retained. No source or derived ratings in repository synchronization.',
          'metadata':metadata,'splits':summary,'split_rule':'Global timestamp70/85percent cut; one first unseen positive timestamp group per user per window; causal strict-earlier history, simultaneous positives retained together; catalog restricted to train observed items.'}
(ROOT/'assets').mkdir(exist_ok=True)
(ROOT/'assets/manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps({'train_rows':len(train),'n_items':len(catalog),'splits':summary}))
