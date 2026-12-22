"""Paired, resumable CPU evaluation. Always launch from the project root."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import random
import time

import mujoco as mj
from control import Lab
from harness import Config, run
from harness_bench import MAIN, DROP, STOP, PRIMITIVES, mark
from live_rua import Session
from model_picker import OPTIONS, available, make_policy

ROOT=Path('tmp/ablation')
BASES=('qwen','internvl','smolvlm')
POLICIES=(*OPTIONS,'rgb-color')
VARIANTS={
    'once':(Config(),DROP), 'no-memory':(Config(memory=False),DROP),
    'no-diagnosis':(Config(diagnose=False),DROP),
    'neither':(Config(memory=False,diagnose=False),DROP),
    'no-guard':(Config(guard=False),STOP),
    'skill':(Config(primitive='skill'),PRIMITIVES),
    'step':(Config(primitive='step'),PRIMITIVES)}
STRESS=(400,401,402,403)


def matrix():
    for policy in POLICIES:
        for seed in MAIN:
            yield 'main',policy,seed
    for policy in BASES:
        for variant,(_,seeds) in VARIANTS.items():
            for seed in seeds:
                yield variant,policy,seed
    for policy in OPTIONS:
        for fault in ('offset','slip'):
            for seed in STRESS:
                yield fault,policy,seed


def design(key):
    variant,name,seed=key
    category,text,expected,fault=MAIN[seed]
    interactive=variant in ('offset','slip')
    cfg=VARIANTS[variant][0] if variant in VARIANTS else Config()
    return dict(variant=variant,policy=name,seed=seed,category=category,instruction=text,
                expected=expected,config=asdict(cfg),fault=variant if interactive else fault,
                budget=1 if variant=='once' else 2,interactive=interactive)


def fingerprint():
    h=hashlib.sha256()
    for path in sorted([*Path('src').glob('*.py'), *Path('assets').rglob('SHA256SUMS'),
                        Path('run'),Path('requirements.lock')]):
        h.update(str(path).encode()+b'\0'+path.read_bytes())
    return h.hexdigest()


class Headless(Session):
    """Exercise Studio interlocks and replanning without GL window or wall pacing."""
    def __init__(self,lab):
        self.lab=lab
        self.speed=1.
        self.reset()

    def service(self,wait=False):
        pass


def trial(key,lab,renderer):
    d=design(key)
    name=d['policy']
    policy='rgb-color' if name=='rgb-color' else make_policy(name)
    operator=None
    if d['interactive']:
        lab.reset(d['seed'])
        operator=Headless(lab)
    config=Config(**d['config'])
    r=run(lab,renderer,policy,d['instruction'],d['seed'],config=config,
          fault=d['fault'],budget=d['budget'],table=config.primitive!='task',
          operator=operator,on_tick=operator.tick if operator else None)
    if r['halt']=='operator_stop':
        raise InterruptedError('STOP')
    if operator:
        r['studio_success']=r['success']
        r['clock_mode']='paused_inference'
        r['realtime']=False
    mark(r,d['expected'])
    if operator:
        r['success'] &= r['studio_success']
    r.update(d,model_id=getattr(policy,'model',None))
    return r


def init_worker(groups):
    global lab,renderer
    group=groups.get()
    if group:
        os.sched_setaffinity(0,group)
    lab=Lab(multi=True)
    renderer=mj.Renderer(lab.m,360,640)


def execute(key):
    return trial(key,lab,renderer)


def filename(key):
    return '-'.join(map(str,key))+'.json'


def save(path,value):
    part=path.with_suffix('.part')
    part.write_text(json.dumps(value,allow_nan=False,ensure_ascii=False)+'\n',encoding='utf8')
    part.replace(path)


def benchmark(workers,out):
    if not 1<=workers<=4:
        raise ValueError('use 1 to 4 workers')
    for name in BASES:
        if not available(name):
            raise RuntimeError(f'Install {name} and the local decoder first')
    keys=list(matrix())
    random.Random(403).shuffle(keys)
    cpus=sorted(os.sched_getaffinity(0)) if hasattr(os,'sched_getaffinity') else []
    groups=[cpus[i::workers] if len(cpus)>=8*workers else [] for i in range(workers)]
    meta=dict(source=fingerprint(),workers=workers,cpus_per_worker=len(groups[0]),episodes=len(keys),
              mujoco=mj.__version__,order_seed=403)
    raw=out/'raw'
    raw.mkdir(parents=True,exist_ok=True)
    path=out/'protocol.json'
    if path.exists() and json.loads(path.read_text())!=meta:
        raise ValueError('protocol changed, use a different --out')
    save(path,meta)
    todo=[key for key in keys if not (raw/filename(key)).exists()]
    ctx=mp.get_context('spawn')
    queue=ctx.Queue()
    for group in groups:
        queue.put(group)
    start=time.monotonic()
    print(meta, 'remaining',len(todo),flush=True)
    if todo:
        with ProcessPoolExecutor(workers,mp_context=ctx,initializer=init_worker,
                                 initargs=(queue,)) as pool:
            jobs={pool.submit(execute,key):key for key in todo}
            try:
                for i,future in enumerate(as_completed(jobs),len(keys)-len(todo)+1):
                    key=jobs[future]
                    row=future.result()
                    save(raw/filename(key),row)
                    print(i,round(time.monotonic()-start,1),*key,int(row['success']),
                          row['halt'],row['model_calls'],flush=True)
            finally:
                for f in jobs:
                    f.cancel()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('--out',type=Path,default=ROOT)
    args=parser.parse_args()
    benchmark(args.workers,args.out)
