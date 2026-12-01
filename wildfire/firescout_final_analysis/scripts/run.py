"""Single bounded final-analysis command. No model training or checkpoint writes."""
from pathlib import Path
import sys,subprocess,argparse,time
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from core import *

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--resume-minutes',type=float);args=ap.parse_args()
    if (ROOT/'results/complete.json').exists():print('Final analysis already complete; all results preserved.');return
    budget=ROOT/'results/budget.json'
    if not budget.exists() or args.resume_minutes:save(budget,dict(start=time.time(),deadline=time.time()+60*(args.resume_minutes or 40),minutes=args.resume_minutes or 40))
    began=time.perf_counter();state='incomplete'
    try:
        for script,marker in [('analyze.py','statistics.json'),('present.py','demo_manifest.json'),('verify.py','numerical_verification.json'),('appcheck.py','app_verification.json'),('sensitivity.py','sensitivity_complete.json'),('documents.py','documents_complete.json')]:
            if (ROOT/'results'/marker).exists():continue
            deadline();stage(script);start=time.perf_counter()
            with (ROOT/'results'/f'{Path(script).stem}.log').open('a',encoding='utf8') as log:subprocess.run([sys.executable,'-u',str(ROOT/'scripts'/script)],stdout=log,stderr=subprocess.STDOUT,check=True)
            with (ROOT/'results/events.jsonl').open('a') as file:file.write(json.dumps(dict(stage=script,seconds=time.perf_counter()-start))+'\n')
        state='complete';save(ROOT/'results/complete.json',dict(complete=True,invocation_seconds=time.perf_counter()-began,checkpoints_unchanged=fingerprint()==read(ROOT/'results/checkpoint_fingerprints_before.json')))
    except (subprocess.CalledProcessError,TimeoutError) as error:state='Recoverable stop: '+str(error);print(state,flush=True)
    stage(state,completed=[p.name for p in (ROOT/'results').glob('*complete.json')]);print(state,flush=True)
if __name__=='__main__':main()
