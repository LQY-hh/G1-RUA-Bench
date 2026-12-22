"""Serial fresh-process latency probes, separate from the 400 scored episodes."""
import json
from pathlib import Path
from time import perf_counter
from statistics import median
import mujoco as mj
from ablation import MAIN, BASES
from control import Lab
from model_picker import make_policy
from perception import capture
from rua_policy import candidates, choose


def main():
    lab=Lab(multi=True)
    rows=[]
    with mj.Renderer(lab.m,360,640) as camera:
        for i,seed in enumerate((400,403,414)):
            lab.reset(seed)
            for _ in range(50):
                lab.tick()
            rgb,cal=capture(lab,camera)
            objects=candidates(rgb,cal)
            for name in BASES[i:]+BASES[:i]:
                policy=make_policy(name)
                text=MAIN[seed][1]
                start=perf_counter()
                code=choose(policy,text,objects,rgb,None)
                dt=perf_counter()-start
                rows.append(dict(policy=name,seed=seed,answer=code,seconds=dt))
                print(seed,name,code,round(dt,3),flush=True)
    result=dict(calls=rows,median_s={name:median(r['seconds'] for r in rows if r['policy']==name)
                                     for name in BASES})
    out=Path('tmp/latency.json')
    out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
