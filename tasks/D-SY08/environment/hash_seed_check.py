"""Synthetic interpreter/launch check; never reads task data or scores a policy."""
from pathlib import Path
import argparse,ast,hashlib,json,subprocess,sys
def main():
    p=argparse.ArgumentParser();p.add_argument('--python',default='/opt/venv/bin/python');p.add_argument('--output',required=True);a=p.parse_args()
    source=Path(__file__).with_name('cpu_worker.py');tree=ast.parse(source.read_text())
    worker=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='Worker')
    init=next(n for n in worker.body if isinstance(n,ast.FunctionDef) and n.name=='__init__')
    env=next(ast.literal_eval(n.value) for n in ast.walk(init) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='env' for t in n.targets))
    calls=[n for n in ast.walk(init) if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='Popen' and n.args and isinstance(n.args[0],ast.List)]
    command=next(n.args[0].elts for n in calls if isinstance(n.args[0].elts[0],ast.Name) and n.args[0].elts[0].id=='python')
    flags=[ast.literal_eval(n) for n in command[1:-1]]
    assert flags==['-P','-s'] and env['PYTHONHASHSEED']=='0' and 'PYTHONPATH' not in env and 'PYTHONHOME' not in env
    probe='import json,os,sys;print(json.dumps({"hash":hash("serving-seed-control"),"seed":os.environ.get("PYTHONHASHSEED"),"ignore_env":sys.flags.ignore_environment,"safe_path":sys.flags.safe_path,"no_user_site":sys.flags.no_user_site,"version":list(sys.version_info[:3])}))'
    results=[]
    for seed in ['0','1','0']:
        r=subprocess.run([a.python,*flags,'-c',probe],env={**env,'PYTHONHASHSEED':seed},capture_output=True,text=True,timeout=10,check=True)
        value=json.loads(r.stdout);assert value['seed']==seed and value['ignore_env']==0 and value['safe_path'] and value['no_user_site']
        results.append(value)
    assert results[0]['hash']==results[2]['hash'] and results[0]['hash']!=results[1]['hash']
    result={'verified':True,'command_flags':flags,'seed_zero_repeatable':True,'seed_environment_honored':True,
        'safe_path':True,'no_user_site':True,'worker_source_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
        'python_version':results[0]['version'],'scientific_scoring_calls':0,'model_calls':0}
    Path(a.output).write_text(json.dumps(result,sort_keys=True)+'\n');print(json.dumps(result))
if __name__=='__main__':main()
