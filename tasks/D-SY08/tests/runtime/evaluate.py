"""Independent causal serving simulator; service costs are modeled, not GPU timing."""
import argparse
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import select
import signal
import statistics
import subprocess
import sys
import tempfile
import time

CONFIG=dict(batch_token_budget=1024,max_batch_sequences=64,kv_capacity_tokens=65536,
 block_size=16,prefill_token_ms=.015,decode_token_ms=.08,decode_context_ms_per_token=.000002,
 batch_overhead_ms=.2,ttft_slo_ms=2000,intertoken_slo_ms=50,max_output_tokens=1024)

class Invalid(Exception):pass
class Infrastructure(Exception):pass

def require(condition,message):
    if not condition:raise Invalid(message)

def blocks(n,c):return ((n+c['block_size']-1)//c['block_size'])*c['block_size']

class ConventionalPolicy:
    """Decode-first continuous batching with FCFS chunked prefill."""
    def __init__(self,config):self.c=config
    def schedule(self,obs):
        c=self.c; rows=sorted(obs['requests'],key=lambda r:(r['arrival_ms'],r['id']))
        active=[r for r in rows if r['prefill_done']>0]
        reserved=sum(blocks(r['prompt_tokens']+c['max_output_tokens'],c) for r in active)
        actions=[]; budget=c['batch_token_budget']
        for r in rows:
            if r['prefill_done']==r['prompt_tokens'] and len(actions)<c['max_batch_sequences'] and budget:
                actions.append({'id':r['id'],'tokens':1});budget-=1
        for r in rows:
            if r['prefill_done']==r['prompt_tokens']:continue
            if len(actions)>=c['max_batch_sequences'] or budget<=0:break
            if not r['prefill_done']:
                cost=blocks(r['prompt_tokens']+c['max_output_tokens'],c)
                if reserved+cost>c['kv_capacity_tokens']:continue
                reserved+=cost
            tokens=min(256,budget,r['prompt_tokens']-r['prefill_done'])
            actions.append({'id':r['id'],'tokens':tokens});budget-=tokens
        return actions

class Worker:
    def __init__(self,source,config,logdir):
        self.total_seconds=0.;self.calls=0
        self.log=open(Path(logdir)/'worker.stderr','ab')
        script=Path(__file__).with_name('policy_worker.py')
        self.proc=subprocess.Popen([sys.executable,'-u',str(script),str(source)],stdin=subprocess.PIPE,
             stdout=subprocess.PIPE,stderr=self.log,start_new_session=True,env={**os.environ,"PYTHONHASHSEED":"0"})
        self.buffer=b''
        try:
            self.send({'config':config})
            if self.read()!= {'ready':True}:raise Invalid('worker_initialization_protocol')
        except BaseException:
            self.close();raise
    def send(self,x):
        try:self.proc.stdin.write((json.dumps(x,separators=(',',':'),allow_nan=False)+'\n').encode());self.proc.stdin.flush()
        except (OSError,BrokenPipeError) as e:raise Invalid('worker_write_failed') from e
    def read(self):
        end=time.monotonic()+10
        while b'\n' not in self.buffer:
            remain=end-time.monotonic()
            if remain<=0:raise Invalid('worker_callback_timeout')
            ready,_,_=select.select([self.proc.stdout],[],[],remain)
            if not ready:raise Invalid('worker_callback_timeout')
            b=os.read(self.proc.stdout.fileno(),65536)
            if not b:raise Invalid('worker_exited_without_action')
            self.buffer+=b
            if len(self.buffer)>8*1024*1024:raise Invalid('worker_reply_too_large')
        line,self.buffer=self.buffer.split(b'\n',1)
        try:return json.loads(line)
        except Exception as e:raise Invalid('worker_non_json_reply') from e
    def schedule(self,obs):
        t=time.perf_counter();self.send({'observation':obs});reply=self.read()
        self.total_seconds+=time.perf_counter()-t;self.calls+=1
        if not isinstance(reply,dict) or set(reply)!= {'actions'}:raise Invalid('worker_policy_error')
        return reply['actions']
    def close(self):
        if getattr(self,'proc',None):
            try:os.killpg(self.proc.pid,signal.SIGTERM)
            except ProcessLookupError:pass
            try:self.proc.wait(timeout=2)
            except subprocess.TimeoutExpired:
                try:os.killpg(self.proc.pid,signal.SIGKILL)
                except ProcessLookupError:pass
                self.proc.wait(timeout=2)
            for f in [self.proc.stdin,self.proc.stdout]:
                if f:f.close()
        if getattr(self,'log',None):self.log.close()

def observe(now,pending,completed):
    keys=('id','arrival_ms','prompt_tokens','prefill_done','generated_tokens','last_token_ms','first_token_ms')
    return {'now_ms':now,'requests':[{k:r[k] for k in keys} for r in pending.values()],
            'completed_since_last_callback':copy.deepcopy(completed)}

def simulate(case,policy,*,capture=False):
    cfg={**CONFIG,**case.get('config_overrides',{})}
    if cfg!=CONFIG:raise Infrastructure('Unfrozen config override')
    requests=case['requests']; pending={};finished=[];completed=[];pos=0;now=0.;decisions=0
    peak=0;tokens_p=0;tokens_d=0;start=time.monotonic();observations=[]
    while pos<len(requests) or pending:
        if not pending:now=max(now,requests[pos]['arrival_ms'])
        while pos<len(requests) and requests[pos]['arrival_ms']<=now:
            r=dict(requests[pos]);r.update(prefill_done=0,generated_tokens=0,last_token_ms=None,first_token_ms=None,max_gap=0.)
            pending[r['id']]=r;pos+=1
        obs=observe(now,pending,completed);completed=[]
        if capture:observations.append(copy.deepcopy(obs))
        acts=policy.schedule(obs);decisions+=1
        require(time.monotonic()-start<=600 and decisions<=2_000_000,'simulation_resource_limit')
        require(isinstance(acts,list) and 0<len(acts)<=cfg['max_batch_sequences'],'empty_or_malformed_action')
        seen=set();consumed=0;pt=0;dt=0;ctx=0;actions=[]
        occupancy=sum(blocks(r['prefill_done']+r['generated_tokens'],cfg) for r in pending.values())
        for action in acts:
            require(isinstance(action,dict) and set(action)=={'id','tokens'},'action_keys')
            rid,t=action['id'],action['tokens']
            require(type(rid) is int and rid in pending and rid not in seen,'request_id')
            require(type(t) is int and t>0,'action_tokens');seen.add(rid);r=pending[rid]
            prefill=r['prefill_done']<r['prompt_tokens']
            n=min(t,r['prompt_tokens']-r['prefill_done']) if prefill else 1
            require(prefill or t==1,'decode_one_token')
            old=r['prefill_done']+r['generated_tokens']
            occupancy+=blocks(old+n,cfg)-blocks(old,cfg)
            consumed+=n
            if prefill:pt+=n
            else:dt+=1;ctx+=old
            actions.append((r,n,prefill))
        require(consumed<=cfg['batch_token_budget'],'token_budget')
        require(occupancy<=cfg['kv_capacity_tokens'],'kv_capacity')
        peak=max(peak,occupancy)
        now+=cfg['batch_overhead_ms']+cfg['prefill_token_ms']*pt+cfg['decode_token_ms']*dt+cfg['decode_context_ms_per_token']*ctx
        for r,n,prefill in actions:
            if prefill:r['prefill_done']+=n
            else:
                r['generated_tokens']+=1
                if r['first_token_ms'] is None:r['first_token_ms']=now
                if r['last_token_ms'] is not None:r['max_gap']=max(r['max_gap'],now-r['last_token_ms'])
                r['last_token_ms']=now
                if r['generated_tokens']==r['response_tokens']:
                    r['finish_ms']=now;finished.append(r);del pending[r['id']]
                    completed.append({k:r[k] for k in ['id','arrival_ms','prompt_tokens','response_tokens','finish_ms']})
        tokens_p+=pt;tokens_d+=dt
    require(len(finished)==len(requests),'uncompleted_requests')
    ttft=[r['first_token_ms']-r['arrival_ms'] for r in finished];gap=[r['max_gap'] for r in finished]
    loss=.5*statistics.mean(math.log1p(t/cfg['ttft_slo_ms']) for t in ttft)+.5*statistics.mean(math.log1p(t/cfg['intertoken_slo_ms']) for t in gap)
    require(math.isfinite(loss) and loss>0,'nonfinite_loss')
    def quantile(a,q):
        s=sorted(a);return s[min(len(s)-1,math.ceil(len(s)*q)-1)]
    result={'loss':loss,'completed_requests':len(finished),'ttft_ms':{str(p):quantile(ttft,p/100) for p in [50,95,99]},
        'intertoken_max_gap_ms':{str(p):quantile(gap,p/100) for p in [95,99]},
        'ttft_slo_violation_rate':statistics.mean(t>cfg['ttft_slo_ms'] for t in ttft),
        'intertoken_slo_violation_rate':statistics.mean(t>cfg['intertoken_slo_ms'] for t in gap),
        'makespan_ms':now,'peak_kv_tokens':peak,'prefill_tokens':tokens_p,'decode_tokens':tokens_d,
        'decisions':decisions,'callback_wall_seconds':getattr(policy,'total_seconds',None),'simulation_wall_seconds':time.monotonic()-start}
    if capture:result['observations']=observations
    return result

def load_cases(path):
    try:cases=json.loads(Path(path).read_text())
    except Exception as e:raise Infrastructure('trace_unavailable') from e
    if not isinstance(cases,list) or not cases:raise Infrastructure('trace_schema')
    seen_cases=set()
    for c in cases:
        if not isinstance(c,dict) or not isinstance(c.get('requests'),list) or not c['requests']:raise Infrastructure('case_schema')
        if c['id'] in seen_cases:raise Infrastructure('duplicate_case')
        seen_cases.add(c['id']);last=-1.;ids=set()
        for r in c['requests']:
            if not isinstance(r,dict) or set(r)!={'id','arrival_ms','prompt_tokens','response_tokens'}:raise Infrastructure('request_schema')
            if type(r['id']) is not int or r['id'] in ids:raise Infrastructure('trace_id')
            ids.add(r['id']);t=r['arrival_ms']
            if not isinstance(t,(int,float)) or not math.isfinite(t) or t<last:raise Infrastructure('trace_time')
            last=t
            if type(r['prompt_tokens']) is not int or not 16<=r['prompt_tokens']<=4096:raise Infrastructure('prompt_range')
            if type(r['response_tokens']) is not int or not 1<=r['response_tokens']<=1024:raise Infrastructure('response_range')
    return cases

def causal_control():
    # Before a completion differs, changing a private response length cannot alter visible history.
    a={'id':'control','requests':[{'id':0,'arrival_ms':0.,'prompt_tokens':16,'response_tokens':4}]}
    b=copy.deepcopy(a);b['requests'][0]['response_tokens']=7
    x=simulate(a,ConventionalPolicy(CONFIG),capture=True)['observations'];y=simulate(b,ConventionalPolicy(CONFIG),capture=True)['observations']
    require(x==y[:len(x)],'causal_prefix_differs')
    return {'future_response_length_changed':[4,7],'common_observations':len(x),'identical':True}

def evaluate(candidate,data,output):
    started=time.perf_counter();result={'task_id':'W5-SY08','isolated':False,'formal_reward_eligible':False,
        'measurement_scope':'Real BurstGPT arrival/token traces; rescaled arrival time and simulated service-cost model, not GPU throughput.',
        'limitations':['Fresh JSONL worker receives causal observations only; same-UID filesystem is not an adversarial private-asset boundary.'],
        'valid':None,'reward':None,'cases':[]}
    try:
        cases=load_cases(data);candidate=Path(candidate).resolve()
        if not candidate.is_file():raise Infrastructure('candidate_source_missing')
        result['sha256']={'candidate':hashlib.sha256(candidate.read_bytes()).hexdigest(),'trace':hashlib.sha256(Path(data).read_bytes()).hexdigest(),'evaluator':hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
        result['causal_control']=causal_control()
        for case in cases:
            baseline=simulate(case,ConventionalPolicy(CONFIG))
            with tempfile.TemporaryDirectory(prefix='serving-worker-') as td:
                worker=Worker(candidate,CONFIG,td)
                try:measured=simulate(case,worker)
                finally:worker.close()
            result['cases'].append({'id':case['id'],'baseline':baseline,'candidate':measured,'improvement':baseline['loss']/measured['loss']})
        native=math.exp(statistics.mean(math.log(c['improvement']) for c in result['cases']))
        result.update(valid=True,reward=native,native_improvement=native,failure_category=None)
    except Invalid as e:result.update(valid=False,reward=0.,failure_category='invalid',error=str(e))
    except Infrastructure as e:result.update(valid=None,reward=None,failure_category='infrastructure',error=str(e))
    except Exception as e:result.update(valid=None,reward=None,failure_category='infrastructure',error=type(e).__name__+': '+str(e))
    result['elapsed_seconds']=time.perf_counter()-started
    output=Path(output);output.parent.mkdir(parents=True,exist_ok=True);output.write_text(json.dumps(result,indent=2)+'\n')
    return result

def main():
    p=argparse.ArgumentParser();p.add_argument('--candidate',required=True);p.add_argument('--data',default=str(Path(__file__).parent/'data/dev.json'));p.add_argument('--output',required=True);a=p.parse_args()
    r=evaluate(a.candidate,a.data,a.output);print(json.dumps({k:r[k] for k in ['valid','reward','failure_category','elapsed_seconds']}))
    return 0 if r['valid'] else 2
if __name__=='__main__':sys.exit(main())
