"""One bounded, resumable Phase 2 execution; completed artifacts are never retrained."""
from pathlib import Path
import sys,subprocess,argparse,threading,os
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from phase2 import *
import psutil

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--minutes',type=float,default=90);ap.add_argument('--resume-minutes',type=float);args=ap.parse_args()
    if (ROOT/'results/complete.json').exists():print('Phase 2 complete; preserving all measured results.');return
    if not (ROOT/'budget.json').exists() or args.resume_minutes:
        duration=args.resume_minutes or args.minutes;save(ROOT/'budget.json',dict(start=time.time(),deadline=time.time()+60*duration,minutes=duration))
    started=time.perf_counter();peak=[0.];stop=threading.Event();proc=psutil.Process()
    def monitor():
        while not stop.wait(1):
            total=0
            for pp in [proc]+proc.children(recursive=True):
                try:total+=pp.memory_info().rss
                except psutil.Error:pass
            peak[0]=max(peak[0],total/2**20)
    thread=threading.Thread(target=monitor,daemon=True);thread.start()
    def stage(script,args,marker):
        if (ROOT/marker).exists():return
        deadline();status(script,arguments=args);t=time.perf_counter()
        with (ROOT/'results'/f'{Path(script).stem}.log').open('a',encoding='utf8') as log:subprocess.run([sys.executable,'-u',str(ROOT/'scripts'/script)]+args,stdout=log,stderr=subprocess.STDOUT,check=True)
        with (ROOT/'events.jsonl').open('a') as file:file.write(json.dumps(dict(script=script,args=args,seconds=time.perf_counter()-t,finished=time.time()))+'\n')
    state='paused'
    try:
        stage('diagnose.py',[],'results/diagnostics.json')
        for name,obj in [('spatial_rank','ranking'),('hybrid_reg','regression'),('hybrid_rank','ranking')]:stage('train.py',[name,'--objective',obj],f'results/{name}_training.json')
        stage('evaluate.py',['select'],'results/hybrid_choice.json')
        chosen=read(ROOT/'results/hybrid_choice.json');objective=chosen['objective'];name=chosen['name']
        for fraction in ['025','050']:stage('train.py',[name+'_'+fraction,'--objective',objective,'--fraction',fraction],f'results/{name}_{fraction}_training.json')
        stage('train.py',[name+'_seed2','--objective',objective,'--seed','20261201'],f'results/{name}_seed2_training.json')
        stage('evaluate.py',['validation'],'results/selection.json')
        stage('evaluate.py',['test'],'results/test_summary.json')
        stage('analyze.py',[],'results/analysis_complete.json')
        state='complete'
    except (subprocess.CalledProcessError,TimeoutError) as e:
        state=str(e);print('Recoverable stop:',state,flush=True)
    finally:
        stop.set();thread.join();record=dict(status=state,invocation_seconds=time.perf_counter()-started,process_tree_rss_peak_mib=peak[0],shared_pages_may_double_count=True)
        runtime=ROOT/'results/runtime.json'
        if runtime.exists():save(ROOT/'results/runtime_history'/f'{int(time.time())}.json',read(runtime))
        save(runtime,record);status(state,**record)
        if state=='complete':
            save(ROOT/'results/complete.json',record)
            with (ROOT/'PHASE2_REPORT.md').open('a',encoding='utf8') as file:file.write(f'\n## Execution envelope\n\nThe completed pipeline invocation took **{record["invocation_seconds"]/60:.1f} minutes**. Sampled parent-plus-child process RSS peaked at **{peak[0]:.0f} MiB**; shared pages may double-count. Torch used four CPU threads; no GPU, paid resource or dataset download was used. If resumed, prior invocations remain in `results/runtime_history` and all stage durations in `events.jsonl`.\n')
if __name__=='__main__':main()
