"""Real MSLR relevance with explicitly simulated, known examination probabilities."""
from pathlib import Path
import json,hashlib,argparse,urllib.request
import numpy as np
import pyarrow.parquet as pq
ROOT=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--raw-root',type=Path,default=ROOT/'assets/raw')
parser.add_argument('--task-root',type=Path,default=ROOT)
args=parser.parse_args();task=args.task_root;raw=args.raw_root
for p in ['environment/data','environment/provenance','tests/private']:(task/p).mkdir(parents=True,exist_ok=True)
download_manifest=raw/'downloads.json'
if not download_manifest.exists():
 source=Path(__file__).resolve().with_name('downloads.json')
 if not source.is_file():raise FileNotFoundError('Pinned downloads.json is required alongside rebuild script or in raw-root')
 raw.mkdir(parents=True,exist_ok=True);download_manifest.write_bytes(source.read_bytes())
downloads=json.loads(download_manifest.read_text())
for asset in downloads:
 dest=raw/asset['file']
 if not dest.exists():urllib.request.urlretrieve(asset['url'],dest)
manifest={'source':'MSLR-WEB10K','mirror':'philipphager/MSLR-WEB10k','revision':'e8b9021084b6824f950175d3d23df7ffbfb14bac','downloads':downloads,'explicit_semisynthetic':True,
 'logging':'Eight independent impressions per document. Logged position determined by feature104 (zero-based) plus independent Gumbel noise scaled by within-query feature std. Examination p=max(.03,position**(-.8)). Independent click Bernoulli p*(2**relevance-1)/15. Original training relevance is private; public clicks are simulated, not observed Bing traffic.',
 'normalization':'Per-query minmax each136feature; constant columnszero. Derived fromqueryfeatures only. No fittedfinal statistics.',
 'splits':{}}
for split,target in [('train',task/'environment/data/train.npz'),('validation',task/'environment/data/dev.npz'),('test',task/'tests/private/final.npz')]:
 p=raw/f'{split}.parquet';exp=next(x for x in downloads if x['file']==p.name)
 if hashlib.sha256(p.read_bytes()).hexdigest()!=exp['sha256']:
    raise ValueError('MSLR checksum mismatch: '+p.name)
 X=[];y=[];offsets=[0];query_ids=[];position=[];prob=[];clicks=[]
 for batch in pq.ParquetFile(p).iter_batches(batch_size=50):
  for row in batch.to_pylist():
   a=np.array(row['features'],dtype=np.float64);lab=np.array(row['labels'],dtype=np.int8);n=len(a)
   assert a.shape==(n,136) and len(lab)==n and np.isfinite(a).all()
   z=(a-a.min(0))/np.maximum(a.max(0)-a.min(0),1e-12)
   X.append(z.astype(np.float32));y.append(lab);offsets.append(offsets[-1]+n);query_ids.append(row['query'])
   if split=='train':
    seed=int.from_bytes(hashlib.sha256(('r03-log-v1:'+str(row['query'])).encode()).digest()[:8],'little');rng=np.random.default_rng(seed)
    score=a[:,104]+rng.gumbel(size=n)*max(float(a[:,104].std()),1e-6)
    order=np.lexsort((np.arange(n),-score));rank=np.empty(n,np.int32);rank[order]=np.arange(1,n+1)
    propensity=np.maximum(.03,rank.astype(np.float64)**(-.8));c=rng.binomial(8,propensity*(np.exp2(lab.astype(float))-1)/15)
    position.append(rank);prob.append(propensity.astype(np.float64));clicks.append(c.astype(np.int16))
 arr={'features':np.concatenate(X),'offsets':np.array(offsets,dtype=np.int64),'query_ids':np.array(query_ids,dtype=np.int64)}
 if split=='train':
  arr.update(position=np.concatenate(position),propensity=np.concatenate(prob),clicks=np.concatenate(clicks),impressions=np.full(offsets[-1],8,dtype=np.int16))
 else:arr['relevance']=np.concatenate(y)
 np.savez_compressed(target,**arr)
 manifest['splits'][split]={'queries':len(query_ids),'documents':offsets[-1],'sha256':hashlib.sha256(target.read_bytes()).hexdigest()}
manifest['data_license']='Microsoft original online agreement applies; public mirror has no license declaration. Original source page retained; no invented open-license claim.'
(ROOT/'assets').mkdir(exist_ok=True)
(ROOT/'assets/manifest.json').write_text(json.dumps(manifest,indent=2))
print(json.dumps(manifest['splits']))
