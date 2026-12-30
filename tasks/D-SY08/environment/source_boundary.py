"""Unchanged simulator, original policy interface, qualified CPU child boundary."""
from pathlib import Path
import hashlib,importlib.util,json,os,sys,tempfile,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cpu_worker as cpu
SCIENCE_SHA="a67b1a079d820e4138301ecea938017e80f88dfa5229d09427269d22ad8ce1ca"
CONTEXT=None

def load_science(path):
    path=Path(path)
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SCIENCE_SHA:
        raise RuntimeError('frozen_simulator_identity_changed')
    spec=importlib.util.spec_from_file_location('serving_science',path)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    return module

class BoundWorker:
    def __init__(self,source,config,logdir):
        self.total_seconds=0.;self.calls=0;self.delegate=None;self.uid=None
        self.context=CONTEXT;self.science=self.context['science']
        source=Path(source).resolve()
        if cpu.file_manifest(source.parent)!=self.context['manifest']:
            raise self.science.Infrastructure('candidate_source_changed_during_evaluation')
        root,uid=self.context['factory'].create(source=source.parent,
            worker_script=Path(__file__).with_name('framed_policy.py'))
        entry=root/'runner/entrypoint.json';entry.write_text(json.dumps({'source':'/submission/'+source.name}));entry.chmod(0o444)
        self.root,self.uid=root,uid
        self.total_deadline=time.monotonic()+610
        try:
            self.delegate=cpu.Worker(root,uid,deadline=self.total_deadline,
                cpus=self.context['cpus'])
            if self.request({'config':config})!={'ready':True}:
                raise self.science.Invalid('worker_initialization_protocol')
            self.total_deadline=time.monotonic()+600
        except BaseException:
            self.close();raise
    def request(self,value):
        self.delegate.deadline=min(self.total_deadline,time.monotonic()+10)
        try:return self.delegate.json(value)
        except cpu.WorkerFailure as error:
            code=str(error)
            reason={'worker_deadline':'worker_callback_timeout','worker_json_invalid':'worker_non_json_reply',
                    'worker_exited':'worker_exited_without_action','worker_exited_incomplete':'worker_exited_without_action',
                    'worker_message_overflow':'worker_reply_too_large'}.get(code,'worker_policy_error')
            raise self.science.Invalid(reason) from error
        finally:self.delegate.deadline=self.total_deadline
    def schedule(self,observation):
        started=time.perf_counter();reply=self.request({'observation':observation})
        self.total_seconds+=time.perf_counter()-started;self.calls+=1
        if not isinstance(reply,dict) or set(reply)!={'actions'}:
            raise self.science.Invalid('worker_policy_error')
        return reply['actions']
    def close(self):
        if self.delegate is None:return
        if not self.delegate.cleanup_complete:self.delegate.close()
        evidence=self.delegate.evidence()
        if not evidence['cleanup_complete']:raise self.science.Infrastructure('worker_cleanup_failed')
        logs=self.context['logs'];logs.mkdir(parents=True,exist_ok=True)
        (logs/(self.root.name+'.stderr')).write_bytes(bytes(self.delegate.stderr_tail))
        if self.uid not in self.context['closed_uids']:
            self.context['closed_uids'].add(self.uid);self.context['workers'].append(evidence)

def evaluate(candidate,data,output,science_path):
    global CONTEXT
    started=time.monotonic();science=load_science(science_path)
    if os.geteuid()!=0:raise RuntimeError('isolated_verifier_root_required')
    cpus=sorted(os.sched_getaffinity(0))[:8]
    if len(cpus)!=8:raise RuntimeError('eight_declared_cpus_required')
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True)
    candidate_path=Path(candidate).absolute()
    if candidate_path.is_symlink():raise RuntimeError('candidate_source_symlink')
    manifest=cpu.file_manifest(candidate_path.parent)
    source_parent=candidate_path.parent.resolve()
    scratch=next((p for p in (Path('/var/tmp'),Path('/tmp')) if p.is_dir() and not p.resolve().is_relative_to(source_parent)),None)
    if scratch is None:raise RuntimeError('candidate_source_root_too_broad')
    with tempfile.TemporaryDirectory(prefix='serving-boundary-',dir=scratch) as temporary:
        factory=cpu.RootFactory(Path(temporary)/'roots')
        CONTEXT={'science':science,'factory':factory,'cpus':cpus,
            'logs':output.parent/'boundary-workers','workers':[],'closed_uids':set(),'manifest':manifest}
        science.Worker=BoundWorker
        result=science.evaluate(candidate,data,output)
        workers=CONTEXT['workers']
        complete=bool(workers) and all(w['cleanup_complete'] for w in workers)
        result['original_isolation_declaration']={'isolated':result.get('isolated'),
            'formal_reward_eligible':result.get('formal_reward_eligible')}
        result['isolated']=complete;result['formal_reward_eligible']=False
        result['artifact_identity']={'files':manifest}
        result['boundary']={'kind':'chroot_separate_uid_data_only_ipc','candidate_imported_by_parent':False,
            'private_assets_in_worker':False,'workers':workers,'cleanup_complete':complete,
            'cpus':cpus,'callback_timeout_seconds':10,'trace_simulation_seconds':600,
            'scientific_source_sha256':hashlib.sha256(Path(science_path).read_bytes()).hexdigest(),
            'policy_source_changed':False,'simulation_scoring_changed':False}
        result['limitations']=['Fixed CPU libraries in an offline runsc verifier; fresh chroot and UID per trace.',
            'Cooperative CPU/RAM resources; no hard memory-limit claim. Broad adversarial coverage remains unmeasured.',
            'The source remains an exploratory draft; formal release qualification is not claimed.']
        result['boundary_total_elapsed_seconds']=time.monotonic()-started
        output.write_text(json.dumps(result,allow_nan=False,indent=2)+'\n')
        CONTEXT=None
        return result
