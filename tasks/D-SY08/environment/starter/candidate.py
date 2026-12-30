"""Decode-first continuous batching and FCFS chunked prefill."""
def blocks(n,c): return ((n+c["block_size"]-1)//c["block_size"])*c["block_size"]

class Scheduler:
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
