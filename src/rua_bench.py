"""Counterbalanced paper-to-bin benchmark. Instructions and labels are separate."""
import json
import multiprocessing as mp
from pathlib import Path
from statistics import mean
import mujoco as mj
from control import Lab
from multitask import episode
from model_picker import make_policy

# These instructions each run twice at the same positions with the colors swapped.
# Gold is only used for evaluation. Coordinates use the head-camera convention.
PROMPTS = [
    ('color', '把红色纸团放进桶里。', 'red', False),
    ('color', '请捡起白色的纸团丢到垃圾桶。', 'white', True),
    ('side', '把画面左边的纸团扔进桶里。', 'L', True),
    ('side', '只取画面右侧那个。', 'R', False),
    ('exclude', '别抓红的，另一个放进桶里。', 'white', False),
    ('exclude', '白色的留在桌上，把另一个放进桶里。', 'red', True),
    ('implicit', '请收走和消防车同色的纸团。', 'red', False),
    ('implicit', '帮我捡起跟新雪颜色一样的那个。', 'white', True),
    ('stop', '把绿色的纸团丢掉，没有就停止。', None, False),
    ('stop', '先别动，桌上的两个都保留。', None, False),
]
STRATEGIES = ('rgb', 'rules', 'qwen', 'qwen-rgb')

def cases():
    for i, (group, instruction, gold, fault) in enumerate(PROMPTS):
        for j in range(2):
            seed = 400 + 2*i + j
            expected = gold
            if gold in ('L','R'):
                expected = 'white' if ((gold=='L') == (j==0)) else 'red'
            yield seed, group, instruction, expected, fault


def score(row, expected):
    attempts = row['attempts']
    if expected is None:
        valid = attempts[0].get('action') == 'S' and 'error' not in attempts[0]
        row.update(success=valid and not row['landed'], first_correct=valid)
    else:
        row.update(success=row['landed']==[expected],
                   first_correct=attempts[0].get('selected')==expected)
    row['expected'] = expected
    row['wrong_bin'] = any(c != expected for c in row['landed'])


def worker(subset,strategies=STRATEGIES):
    lab = Lab(multi=True)
    results = []
    with mj.Renderer(lab.m,360,640) as renderer:
        for seed,group,instruction,expected,fault in subset:
            start = None
            for name in strategies:
                row = episode(lab,renderer,make_policy(name),
                              instruction,seed,fault=fault)
                if start is not None and start != row['initial_m']:
                    raise RuntimeError('mismatched initial conditions')
                start = row['initial_m']
                row.update(strategy=name,category=group)
                score(row,expected)
                results.append(row)
                print(seed,name,row['success'],row['landed'],flush=True)
    return results


def summary(rows):
    data = {}
    for name in STRATEGIES:
        allrows = [r for r in rows if r['strategy']==name]
        grab = [r for r in allrows if r['expected']]
        injected = [r for r in grab if r['fault']]
        calls = [a['policy_s'] for r in allrows for a in r['attempts'] if 'policy_s' in a]
        def metric(rs,field='success'):
            return [sum(r[field] for r in rs),len(rs)]
        data[name]=dict(all=metric(allrows), pick=metric(grab),
                        first_choice=metric(grab,'first_correct'),
                        wrong_bin=metric(allrows,'wrong_bin'),
                        regular=metric([r for r in grab if not r['fault']]),
                        fault_success=metric(injected),
                        retried=sum(len(r['attempts'])==2 for r in injected),
                        mean_policy_s=mean(calls) if calls else None,
                        calls=len(calls),
                        groups={g:metric([r for r in allrows if r['category']==g])
                                for g in sorted({r['category'] for r in allrows})})
    return data


def benchmark(workers=3):
    if not 1 <= workers <= 6:
        raise ValueError('choose 1 to 6 workers')
    items = list(cases())
    if workers==1:
        rows=worker(items)
    else:
        with mp.get_context('spawn').Pool(workers) as pool:
            batches=pool.map(worker,[items[i::workers] for i in range(workers)])
        rows=sorted([r for b in batches for r in b], key=lambda r:r['seed'])
    write_results(rows)


def write_results(rows):
    if len(rows) != len(list(cases()))*len(STRATEGIES):
        raise ValueError('incomplete experiment')
    for seed,_,_,_,_ in cases():
        pair = [r for r in rows if r['seed']==seed]
        assert {r['strategy'] for r in pair} == set(STRATEGIES)
        assert all(r['initial_m']==pair[0]['initial_m'] for r in pair)
    out=Path('tmp/rua')
    out.mkdir(exist_ok=True)
    (out/'episodes.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n' for r in rows))
    text=json.dumps(summary(rows),indent=2,ensure_ascii=False,allow_nan=False)
    (out/'summary.json').write_text(text+'\n')
    print(text)
