"""Stage-resumable CPU pilot; does not reset an existing compute deadline implicitly."""
from common import *
import argparse,subprocess,threading,psutil

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--after-running-forecaster',action='store_true');parser.add_argument('--resume-minutes',type=float);parser.add_argument('--no-optional-curves',action='store_true');args=parser.parse_args()
    if args.resume_minutes:
        save(HERE/'budget.json',dict(start=time.time(),deadline=time.time()+60*args.resume_minutes,minutes=args.resume_minutes,resumed=True))
    elif not (HERE/'budget.json').exists():save(HERE/'budget.json',dict(start=time.time(),deadline=time.time()+3600,minutes=60))
    peak=[0.];stop=threading.Event();proc=psutil.Process();training=[]
    for p in psutil.process_iter(['cmdline']):
        try:
            if any(str(a).replace('\\','/').endswith('/active_sensing/train_forecaster.py') for a in p.info['cmdline'] or []):training.append(p)
        except psutil.Error:pass
    def monitor():
        while not stop.wait(.5):
            processes=[proc]+proc.children(recursive=True)+training;seen=set();rss=0
            for p in processes:
                if p.pid in seen:continue
                seen.add(p.pid)
                try:rss+=p.memory_info().rss
                except psutil.Error:pass
            peak[0]=max(peak[0],rss/2**20)
    worker=threading.Thread(target=monitor,daemon=True);worker.start();start=time.perf_counter();status='incomplete'
    def command(script,*argv):
        budget();subprocess.run([os.sys.executable,'-u',str(HERE/script),*argv],check=True)
    try:
        if args.after_running_forecaster:
            while not (HERE/'calibration.json').exists():budget();time.sleep(5)
        else:command('audit.py');command('verify.py');command('train_forecaster.py')
        from acquisition import diagnostic,generate,fit_utility
        d=diagnostic()
        if d['mean_best_candidate_gain']<=1e-6:
            status='fundamental diagnostic blocked: model insensitive or no utility; research hypothesis inconclusive'
            return
        generate('train');generate('eval');fit_utility()
        # Cheap, map-based utility learning curves before viewing test outcomes.
        if remaining()>1200 and not args.no_optional_curves:
            fit_utility(.25,name='utility_maps25');fit_utility(.5,name='utility_maps50')
            fit_utility(scenario_count=1,name='utility_scenarios1');fit_utility(scenario_count=3,name='utility_scenarios3')
            fit_utility(seed=1729,name='utility_seed2')
        if not (HERE/'selection.json').exists():command('evaluate.py','validation')
        if not (HERE/'confidence_intervals.json').exists():command('evaluate.py','test')
        # Optional forecaster data-size curves after essential diagnostics/evaluation.
        if remaining()>750 and not args.no_optional_curves:
            from train_forecaster import fit
            epochs=len(read(HERE/'forecaster_training.json')['history'])
            fit('forecast_maps25',.25,epochs,stage_seconds=300)
            if remaining()>450:fit('forecast_maps50',.5,epochs,stage_seconds=400)
        status='core stages completed'
    except (TimeoutError,subprocess.CalledProcessError) as error:
        status=str(error);print('Stopped safely; caches/checkpoints retained:',status,flush=True)
    finally:
        stop.set();worker.join()
        previous=HERE/'runtime.json'
        if previous.exists():save(HERE/'runtime_attempts'/f'{int(time.time())}.json',read(previous))
        save(previous,dict(invocation_seconds=time.perf_counter()-start,elapsed_since_budget_start_seconds=time.time()-read(HERE/'budget.json')['start'],sampled_process_tree_rss_peak_mib=peak[0],
            memory_scope='parent+children and external forecaster sampled from pipeline launch; shared pages may double count; not guaranteed whole-run peak',status=status,gpu_available=torch.cuda.is_available()))
        print('FireScout status:',status,flush=True)
if __name__=='__main__':main()
