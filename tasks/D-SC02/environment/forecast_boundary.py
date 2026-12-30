"""Trusted metric parent; no submitted module or serialized predictor is loaded."""
from pathlib import Path
import base64,hashlib,importlib.util,io,json,os,sys,tempfile,time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cpu_worker as cpu
SCIENCE_SHA="198ba68e8144eca9078cdfdd4313036fa4b6a06dd85ad123df6af11b0526810c"
def science():
 p=Path(__file__).with_name('frozen_evaluate.py')
 if hashlib.sha256(p.read_bytes()).hexdigest()!=SCIENCE_SHA:raise RuntimeError('frozen_science_changed')
 spec=importlib.util.spec_from_file_location('forecast_science',p);module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module);return module
def read_prediction(raw):
 if len(raw)>4*1024*1024:raise ValueError('prediction file size')
 value=np.load(io.BytesIO(raw),allow_pickle=False)
 if not isinstance(value,np.ndarray) or value.shape!=(3,12) or value.dtype.kind not in 'fiu' or not np.isfinite(value).all() or (value<0).any():raise ValueError('invalid prediction')
 return value
def packet(inputs,index):
 return {'op':'predict','history':inputs['history'][index].tolist(),
  'history_mask':inputs['history_mask'][index].tolist(),'calendar':inputs['calendar'][index].tolist()}
def evaluate(candidate,data_dir,split):
 original=science();started=time.monotonic();worker=None;identity=None;evidence=None
 result={'task_id':'W6-SC02','split':split,'valid':None,'reward':None,'failure_category':None,
  'isolated':False,'formal_reward_eligible':False,'metrics':None,'baseline':None,'execution':{},'artifact_identity':None}
 stage='assets';timings={}
 try:
  if os.geteuid()!=0:raise RuntimeError('trusted_parent_root_required')
  cpus=sorted(os.sched_getaffinity(0))[:8]
  if len(cpus)!=8:raise RuntimeError('eight_cpus_required')
  train,inputs,targets,scale=original.load_assets(data_dir,split)
  stage='artifact';candidate=Path(candidate).absolute()
  if candidate.is_symlink() or not candidate.is_file():raise ValueError('candidate_entrypoint_invalid')
  identity=cpu.file_manifest(candidate.parent)
  result['artifact_identity']={'files':identity,'entrypoint':candidate.name}
  scratch=next((p for p in [Path('/var/tmp'),Path('/tmp')] if p.is_dir() and not p.resolve().is_relative_to(candidate.parent.resolve())),None)
  if scratch is None:raise ValueError('source_root_too_broad')
  stage='infrastructure'
  with tempfile.TemporaryDirectory(prefix='forecast-boundary-',dir=scratch) as temporary:
   temporary=Path(temporary);data=temporary/'train-only';data.mkdir();np.savez(data/'train.npz',**train)
   factory=cpu.RootFactory(temporary/'roots');root,uid=factory.create(source=candidate.parent,worker_script=Path(__file__).with_name('forecast_worker.py'),data=data)
   entry=root/'runner/entrypoint.json';entry.write_text(json.dumps({'candidate':'/submission/'+candidate.name}));entry.chmod(0o444)
   wall_start=time.perf_counter();deadline=time.monotonic()+900
   stage='candidate';worker=cpu.Worker(root,uid,deadline=deadline,cpus=cpus,process_limit=256)
   try:
    if worker.exchange(b'{"op":"fit"}')!=b'fit-ready-v1':raise ValueError('fit_marker_invalid')
    fitted=time.perf_counter();timings['train_seconds']=fitted-wall_start
    rows=[]
    for index in range(len(inputs['history'])):
     raw=worker.exchange(json.dumps(packet(inputs,index),allow_nan=False,separators=(',',':')).encode())
     rows.append(read_prediction(raw))
    if worker.exchange(b'{"op":"close"}')!=b'closed-v1':raise ValueError('close_marker_invalid')
    timings['infer_seconds']=time.perf_counter()-fitted
   finally:
    worker.close();evidence=worker.evidence()
   predictions=np.stack(rows);original.validate_predictions(predictions,len(inputs['history']))
   stage='metrics';result['metrics']=original.native_metrics(predictions,targets['target'],targets['target_mask'],scale)
   raw=io.BytesIO();np.save(raw,predictions,allow_pickle=False)
   result['metrics'].update(prediction_sha256=hashlib.sha256(raw.getvalue()).hexdigest(),**timings)
   if split=='final':
    prior_path=Path(__file__).with_name('frozen_baseline_final.json');prior=json.loads(prior_path.read_text())
    for name,expected in prior['data_sha256'].items():
     if hashlib.sha256((Path(data_dir)/name).read_bytes()).hexdigest()!=expected:raise RuntimeError('prior_baseline_data_binding_changed')
    result['baseline']=prior['baseline'];result['baseline_reuse']={'status':'reused_original_source_bound_report','new_fit_calls':0,'new_score_calls':0,'source_report_sha256':prior['source_report_sha256'],'timings':'historical timings retained, not measured in this episode'}
   else:result['baseline_reuse']={'status':'no_new_baseline_fit_or_score','private_baseline_exposed':False,'public_baseline_report':None}
   result['valid']=True;result['reward']=result['metrics']['reward']
 except Exception as error:
  if stage in {'artifact','candidate'} or (isinstance(error,original.Failure) and error.candidate):
   result.update(valid=False,reward=0.,failure_category='candidate_execution_failure',failure_code=type(error).__name__)
  else:result.update(valid=None,reward=None,failure_category='infrastructure_error',failure_code=type(error).__name__,failure_detail=str(error))
 finally:
  if worker is not None and not worker.cleanup_complete:
   try:worker.close();evidence=worker.evidence()
   except Exception:result.update(valid=None,reward=None,failure_category='infrastructure_cleanup_failure')
  complete=bool(evidence and evidence['cleanup_complete'])
  result['isolated']=complete
  result['boundary']={'kind':'chroot_separate_uid_data_only_ipc','candidate_imported_by_parent':False,
   'private_targets_in_worker':False,'fit_files':['train.npz'],'queries_preloaded_in_worker':False,
   'queries_released':'one at a time after fixed wrapper fit marker','workers':[evidence] if evidence else [],
   'cleanup_complete':complete,'scientific_source_sha256':SCIENCE_SHA,
   'phase_marker_limit':'No comprehensive guarantee against deliberate in-process descriptor/protocol spoofing is claimed.'}
  result['execution'].update(timings);result['execution']['evaluator_wall_seconds']=time.monotonic()-started
  result['_worker_stderr_b64']=base64.b64encode(bytes(worker.stderr_tail) if worker is not None else b'').decode()
  result['limitations']=['Exploratory draft; frontier difficulty remains unmeasured.',
   'CPU/RAM reservations are cooperative, not hard peak-memory enforcement.',
   'Fit/query ordering is the fixed wrapper protocol; native-code/descriptor tampering is not comprehensively certified.']
 return result
