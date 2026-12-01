"""Bounded final-development job. Stage caches/checkpoints make interruptions recoverable."""
from pathlib import Path
import sys,time,subprocess,json,os,threading
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from final_core import *
import argparse,psutil

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--hours',type=float,default=4);parser.add_argument('--resume-hours',type=float);parser.add_argument('--after-data-preparation',action='store_true');args=parser.parse_args()
    if all((ROOT/path).exists() for path in ['results/calibration.json','results/label_generation.json','results/acquisition_training.json','results/final_summary.json','results/efficiency.csv']):
        print('All final stages are complete. Preserving models, evaluation, original runtime measurements and budget without rerunning.',flush=True);return
    budget=ROOT/'compute_budget.json'
    if args.resume_hours or not budget.exists():save(budget,dict(start=time.time(),deadline=time.time()+3600*(args.resume_hours or args.hours),hours=args.resume_hours or args.hours))
    start=time.perf_counter();peak=[0.];stop=threading.Event();process=psutil.Process()
    def monitor():
        while not stop.wait(1):
            value=0
            for child in [process]+process.children(recursive=True):
                try:value+=child.memory_info().rss
                except psutil.Error:pass
            peak[0]=max(peak[0],value/2**20)
    worker=threading.Thread(target=monitor,daemon=True);worker.start()
    def stage(script,marker,description):
        if (ROOT/marker).exists():print('Preserving completed stage',script,flush=True);return
        deadline();update_status(script,description,command=f'python scripts/{script}');t=time.perf_counter()
        with (ROOT/'results'/(Path(script).stem+'.log')).open('a',encoding='utf-8') as log:
            subprocess.run([sys.executable,'-u',str(ROOT/'scripts'/script)],stdout=log,stderr=subprocess.STDOUT,check=True)
        with (ROOT/'job_events.jsonl').open('a') as f:f.write(json.dumps(dict(stage=script,seconds=time.perf_counter()-t,finished_unix=time.time()))+'\n')
    status='incomplete'
    try:
        if args.after_data_preparation:
            while not (ROOT/'data/audit.json').exists():deadline();time.sleep(5)
        else:stage('prepare_final.py','data/audit.json','Audit expanded chunks and protected original-map splits')
        stage('train_forecaster.py','results/calibration.json','Warm-start and train stronger mask-aware forecaster')
        stage('generate_labels.py','results/label_generation.json','Generate final-backbone counterfactual AP/loss supervision on disjoint maps')
        stage('train_acquisition.py','results/acquisition_training.json','Train spatial utility model, linear and pooled architecture controls')
        stage('evaluate_final.py','results/final_summary.json','Freeze validation choices; evaluate fresh final test and paired confidence intervals')
        stage('benchmark.py','results/efficiency.csv','Measure acquisition-only and shared end-to-end latency/memory')
        status='Final models/evaluation complete';update_status('completed',status)
    except (TimeoutError,subprocess.CalledProcessError) as error:
        status=str(error);update_status('paused',status);print('Saved recoverable state:',status,flush=True)
    finally:
        stop.set();worker.join();path=ROOT/'results/runtime.json'
        if path.exists():save(ROOT/'results/runtime_history'/f'{int(time.time())}.json',read(path))
        save(path,dict(status=status,invocation_seconds=time.perf_counter()-start,sampled_process_tree_rss_peak_mib=peak[0],gpu_available=torch.cuda.is_available(),shared_pages_may_double_count=True))
        print(status,flush=True)
if __name__=='__main__':main()
