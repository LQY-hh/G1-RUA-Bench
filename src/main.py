"""Local experiment runner. Invoked by ./run."""
import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from control import Lab
from task import baseline, serve, truth


@contextmanager
def record(lab, enabled, stem):
    if not enabled:
        yield None
        return
    import imageio_ffmpeg as ffmpeg
    import mujoco as mj
    from display import Dashboard,W,H
    gl=mj.GLContext(W,H)
    gl.make_current()
    ui=Dashboard(lab,True)
    stream=ffmpeg.write_frames(f'tmp/{stem}.mp4',(W,H),fps=25,codec='libx264',
                               pix_fmt_out='yuv420p',output_params=['-movflags','+faststart'],
                               quality=8,ffmpeg_log_level='error')
    stream.send(None)
    try:
        yield ui,stream
    finally:
        stream.close()
        ui.close()
        gl.free()


def run_trial(lab,video=False,negative=False,seed=None,policy='fixed'):
    rgb = policy != 'fixed'
    variant = rgb or seed is not None
    stem = policy + '-' + ('center' if seed is None else str(seed))
    path=Path('tmp/open-fingers.jsonl' if negative else 'tmp/episode.jsonl')
    if variant:
        path=Path(f"tmp/{stem}.jsonl")
    last=-1
    with record(lab,video,stem if variant else 'paper-to-bin') as recorder, path.open('w') as out:
        select=None
        if rgb:
            ui=recorder[0]
            ui.rgb=True
            select=ui.estimate
        for i,(phase,o) in enumerate(baseline(lab,not negative,select,inward=policy=='rgb-inward')):
            row={'phase':phase,**o,**truth(lab)}
            out.write(json.dumps(row,allow_nan=False)+'\n')
            if o['score']!=last:
                print(f"{o['sim_s']:5.2f} s  {phase:10}  {o['score']:3}/100",flush=True)
                last=o['score']
            if recorder and i%2==0:
                ui,stream=recorder
                ui.draw(phase)
                pixels=ui.pixels()
                stream.send(pixels)
                if i in (270,444):
                    from PIL import Image
                    Image.fromarray(pixels).save('tmp/'+(stem+'-' if variant else '')+('lift' if i==270 else 'result')+'.png')
        if recorder:
            for _ in range(20):
                stream.send(pixels)
    print(json.dumps(truth(lab)))
    return lab.score


def main():
    parser=argparse.ArgumentParser(description='G1-RUA-Bench | offline CPU simulation')
    modes = parser.add_subparsers(dest='mode', required=True)
    for name in ('view','video','check','serve','negative','stand','client','benchmark'):
        sub = modes.add_parser(name)
        if name in ('view','video','check','client','benchmark'):
            sub.add_argument('--seed', type=int, default=100 if name in ('client','benchmark') else None)
        if name in ('view','video','check'):
            sub.add_argument('--policy', choices=['fixed','rgb','rgb-inward'], default='fixed')
        if name=='client':
            sub.add_argument('--inward',action='store_true')
        if name=='benchmark':
            sub.add_argument('--count',type=int,default=24)
            sub.add_argument('--workers',type=int,default=2)
    demo = modes.add_parser('rua', help='two-object instructions, offline CPU')
    from action_tasks import TASKS,COLORS,instruction
    demo.add_argument('--instruction')
    demo.add_argument('--task',choices=TASKS,help='live motion preset')
    demo.add_argument('--color',choices=COLORS,help='live target color')
    demo.add_argument('--seed', type=int, default=30)
    from model_picker import OPTIONS
    demo.add_argument('--policy', choices=OPTIONS, default='hybrid')
    demo.add_argument('--attempts', type=int, choices=[1,2], default=2)
    demo.add_argument('--primitive',choices=['task','skill','step'], default='task')
    demo.add_argument('--table', action='store_true', help='explicit state table for Qwen tool decisions')
    demo.add_argument('--listen-stop', action='store_true', help='any stdin line stops the simulation')
    fault = demo.add_mutually_exclusive_group()
    fault.add_argument('--disturbance',choices=['drop','offset','slip'])
    fault.add_argument('--fault', action='store_true', help='drop first close command')
    output=demo.add_mutually_exclusive_group()
    output.add_argument('--video', action='store_true',help='write tmp/harness/demo.mp4 (offline)')
    output.add_argument('--live', action='store_true',help='interactive MuJoCo window with live model decisions')
    demo.add_argument('--paused',action='store_true',help='wait for Space before starting --live')
    demo.add_argument('--autostart', action='store_true',help='start the first live task without waiting for Enter')
    suite = modes.add_parser('rua-bench', help='paired two-object trials')
    suite.add_argument('--workers', type=int, default=3)
    harness = modes.add_parser('harness-bench', help='paired guard, retry and action granularity ablations')
    harness.add_argument('--workers', type=int, default=3)
    vlm = modes.add_parser('vlm-bench',help='matched offline VLM trials')
    vlm.add_argument('--workers', type=int, default=2)
    args=parser.parse_args()
    seed=getattr(args,'seed',None)
    if seed is not None and not 0<=seed<2**32:
        parser.error('--seed must be between 0 and 4294967295')
    if args.mode=='benchmark' and (args.count<1 or seed+args.count>2**32):
        parser.error('benchmark needs a nonempty range of unsigned 32-bit seeds')
    if hasattr(args,'workers'):
        limit={'benchmark':8,'rua-bench':6,'harness-bench':6,'vlm-bench':4}[args.mode]
        if not 1<=args.workers<=limit:
            parser.error(f'--workers must be between 1 and {limit}')
    if args.mode=='vlm-bench':
        from vlm_bench import benchmark
        benchmark(args.workers)
        return
    if args.mode=='harness-bench':
        from harness_bench import benchmark
        benchmark(args.workers)
        return
    if args.mode=='rua':
        if args.task or args.color:
            if not args.live or args.instruction is not None:
                parser.error('use --task and --color in live mode without --instruction')
        if args.instruction is None:
            if not args.live:
                parser.error('offline rua requires --instruction')
            args.instruction=instruction(args.task or 'bin',args.color or 'red')
        args.task=args.task or 'bin'
        if len(args.instruction)>256:
            parser.error('--instruction is limited to 256 characters')
        if args.live and args.primitive=='task':
            # ./run live adds the skill prompt by default. Task mode has no tool call.
            args.table=False
        from rua_demo import demo
        demo(args)
        return
    if args.mode=='rua-bench':
        from rua_bench import benchmark
        benchmark(args.workers)
        return
    if args.mode=='benchmark':
        from experiment import benchmark
        benchmark(seed,args.count,args.workers)
        return
    if args.mode=='client':
        from client import demo
        print('Score',demo(seed,args.inward))
        return
    lab=Lab()
    lab.reset(seed)
    if args.mode=='view':
        from display import live
        live(lab,seed,args.policy)
    elif args.mode=='check' and args.policy!='fixed':
        import mujoco as mj
        from experiment import evaluate
        with mj.Renderer(lab.m,360,640) as renderer:
            row = evaluate(lab, renderer, seed, args.policy)
        print(json.dumps(row, allow_nan=False))
    elif args.mode=='serve':
        serve(lab)
    elif args.mode=='stand':
        for _ in range(500):
            lab.tick()
        print(json.dumps(truth(lab)))
    else:
        negative=args.mode=='negative'
        score=run_trial(lab,args.mode=='video',negative,seed,getattr(args,'policy','fixed'))
        if seed is None and score!=(0 if negative else 100):
            raise SystemExit('unexpected task score')


if __name__=='__main__':
    main()
