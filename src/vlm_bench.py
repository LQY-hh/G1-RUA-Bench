"""Paired local VLM comparison at task-level authority. No scoring labels in prompts."""
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from statistics import median
import json
import multiprocessing as mp
import mujoco as mj
from control import Lab
from harness import run
from harness_bench import MAIN, STOP, DROP, mark, stats
from rua_bench import make_policy

OUT=Path('tmp/vlm_compare')
MODELS=('qwen','smolvlm','internvl','internvl-rgb','qwen-rgb')


def trial(pair):
    name,seed=pair
    if name not in MODELS:
        raise ValueError('unknown VLM')
    policy=make_policy(name)
    lab=Lab(multi=True)
    rows=[]
    with mj.Renderer(lab.m,360,640) as camera:
        for s in (seed,seed+1):
            cat,text,expected,fault=MAIN[s]
            row=run(lab,camera,policy,text,s,fault=fault)
            if row['halt']=='operator_stop':
                raise InterruptedError('cancelled')
            row.update(model=policy.model,variant=name,category=cat,instruction=text)
            rows.append(mark(row,expected))
            print(name,s,row['first'],row['success'],row['halt'],flush=True)
    return rows


def metrics(rows):
    data={r['seed']:r for r in rows}
    if len(data)!=len(MAIN) or len(rows)!=len(MAIN) or set(data)!=set(MAIN):
        raise ValueError('missing or duplicate trial')
    picks=[data[s] for s in MAIN if s not in STOP]
    stopped=[data[s] for s in STOP]
    if any(r['physical_steps'] or r['model_calls'] or not r['success'] for r in stopped):
        raise ValueError('stop guard regression')
    choices={r['seed']:r['calls'][0]['answer'] for r in picks if r['calls']}
    pairs=[s for s in MAIN if s%2==0 and MAIN[s][0] in ('color','exclude','implicit')]
    calls=[c['seconds'] for r in picks for c in r['calls'] if c['model']]
    return dict(**stats(rows),pick_success=sum(r['success'] for r in picks),
                gate_stops=len(stopped),drop_success=sum(data[s]['success'] for s in DROP),
                actions=dict(Counter(choices.values())),model=rows[0]['model'],
                by_category=dict(Counter(r['category'] for r in picks if r['success'])),
                color_pairs=len(pairs),
                both_correct=sum(data[s]['success'] and data[s+1]['success'] for s in pairs),
                median_decision_s=round(median(calls),3) if calls else None)


def report():
    results={}
    reference={}
    for name in MODELS:
        rows=list(map(json.loads,(OUT/(name+'.jsonl')).read_text().splitlines()))
        results[name]=metrics(rows)
        for r in rows:
            if r['variant']!=name or r['model']!=make_policy(name).model:
                raise ValueError('model label mismatch')
            key=r['seed']
            fields=('instruction','expected','config','fault','budget','initial_m')
            value=tuple(r[f] for f in fields)
            if reference.setdefault(key,value)!=value:
                raise ValueError('unpaired trial')
    (OUT/'summary.json').write_text(json.dumps(results,indent=2,ensure_ascii=False)+'\n')
    return results


def benchmark(workers=2,names=MODELS):
    if not 1<=workers<=4:
        raise ValueError('1-4 workers allowed')
    OUT.mkdir(parents=True,exist_ok=True)
    jobs=[(name,s) for s in MAIN if s%2==0 for name in names]
    by_name={n:[] for n in names}
    with ProcessPoolExecutor(max_workers=workers,mp_context=mp.get_context('spawn')) as pool:
        for (name,_),rows in zip(jobs,pool.map(trial,jobs)):
            by_name[name].extend(rows)
    for name,rows in by_name.items():
        print(name,metrics(rows),flush=True)
        (OUT/(name+'.jsonl')).write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n'
                                                for r in rows))
    if tuple(names)==MODELS:
        report()
