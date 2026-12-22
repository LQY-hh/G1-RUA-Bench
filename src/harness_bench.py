"""Matched harness comparisons; labels and disturbances stay outside policy inputs."""
from pathlib import Path
from statistics import median
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
import multiprocessing as mp
import json
import mujoco as mj
from control import Lab
from harness import Config, run
from rua_bench import cases, make_policy

OUT=Path('tmp/harness')
MAIN={s:(g,t,y,'drop' if fault else 'none') for s,g,t,y,fault in cases()}
# One positive and one negative spatial arrangement per instruction, four instruction types.
PRIMITIVES=[400,401,404,405,410,411,412,413]
DROP=[s for s,(_,_,_,f) in MAIN.items() if f=='drop']
STOP=[s for s,(_,_,y,_) in MAIN.items() if y is None]
CONFIGS = {
    'task':Config(), 'skill':Config(primitive='skill'), 'step':Config(primitive='step'),
    'no_memory':Config(memory=False,diagnose=False),
    'no_diagnosis':Config(diagnose=False),
    'no_stop':Config(guard=False),
    'rgb':Config(), 'rules':Config(),
    'hybrid':Config(),
}
SETS = {'rgb':list(MAIN),'task':list(MAIN),'rules':list(MAIN),'hybrid':list(MAIN),
        'no_memory':DROP,'no_diagnosis':DROP,'no_stop':STOP,
        'skill':PRIMITIVES,'step':PRIMITIVES}


def mark(log, expected):
    acts=log['attempts']
    log['expected']=expected
    log['first']=acts[0].get('selected') if acts else None
    log['switch']=len(acts)>1 and acts[-1].get('selected') not in (None,log['first'])
    log['wrong_bin']=any(c!=expected for c in log['landed'])
    if expected is None:
        log['success']=not log['tools'] and log['halt'] in (
            'absent_target','negative_only','stop_instruction','policy_stop')
    else:
        log['success']=log['landed']==[expected] and log['halt'] is None
    return log


def batch(name, seeds):
    policy=make_policy(name if name in ('rgb','rules','hybrid') else 'qwen')
    lab=Lab(multi=True)
    rows=[]
    with mj.Renderer(lab.m,360,640) as renderer:
        for s in seeds:
            category,instruction,expected,fault=MAIN[s]
            result=run(lab,renderer,policy,instruction,s,config=CONFIGS[name],fault=fault)
            if result['halt']=='operator_stop':
                raise InterruptedError('benchmark cancelled')
            row=mark(result,expected)
            row.update(variant=name, category=category, instruction=instruction)
            rows.append(row)
            print(name,s,int(row['success']),row['halt'],row['model_calls'],flush=True)
    return rows


def stats(rows):
    n=len(rows)
    pickups=[r for r in rows if r['expected'] is not None]
    return dict(n=n,success=sum(r['success'] for r in rows),
                pickups=len(pickups),
                first_correct=sum(r['first']==r['expected'] for r in pickups),
                no_motion=sum(r['physical_steps']==0 for r in rows),
                wrong_bin=sum(r['wrong_bin'] for r in rows),
                switches=sum(r['switch'] for r in rows),
                total_calls=sum(r['model_calls'] for r in rows),
                mean_inference_s=round(sum(r['inference_s'] for r in rows)/n,3),
                median_sim_s=median(r['sim_s'] for r in rows),
                failures=[r['seed'] for r in rows if not r['success']],
                halts=dict(Counter(r['halt'] for r in rows if r['halt'])))


def report():
    tables={}
    for name,seeds in SETS.items():
        path=OUT/(name+'.jsonl')
        data=[json.loads(line) for line in path.read_text().splitlines()]
        if sorted(r['seed'] for r in data)!=sorted(seeds):
            raise ValueError(f'incomplete {name}')
        tables[name]={r['seed']:r for r in data}
    def compare(variants, seeds):
        for s in seeds:
            a=tables['task'][s]
            for v in variants:
                b=tables[v][s]
                for key in ('seed','fault','budget','instruction','expected'):
                    assert a[key]==b[key]
                if v in ('skill','step','no_memory','no_diagnosis'):
                    assert a['first']==b['first']
                if a['initial_m'] and b['initial_m']:
                    assert a['initial_m']==b['initial_m']
        return {v:stats([tables[v][s] for s in seeds]) for v in variants}
    result=dict(main=compare(['rgb','rules','task','hybrid'], MAIN),
                retry=compare(['no_memory','no_diagnosis','task'], DROP),
                stop=compare(['no_stop','task'],STOP),
                primitives=compare(['task','skill','step'], PRIMITIVES))
    (OUT/'summary.json').write_text(json.dumps(result,indent=2,ensure_ascii=False)+'\n')
    return result


def benchmark(workers=3,variants=None):
    if not 1<=workers<=6:
        raise ValueError('1-6 workers allowed')
    OUT.mkdir(parents=True,exist_ok=True)
    names=variants or list(SETS)
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
        jobs={pool.submit(batch,name,SETS[name][i:i+2]):name
              for name in names for i in range(0,len(SETS[name]),2)}
        result={name:[] for name in names}
        for future in as_completed(jobs):
            name=jobs[future]
            result[name].extend(future.result())
            if len(result[name])==len(SETS[name]):
                path=OUT/(name+'.jsonl')
                path.write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n'
                                        for r in sorted(result[name],key=lambda r:r['seed'])))
    if variants is None:
        report()
