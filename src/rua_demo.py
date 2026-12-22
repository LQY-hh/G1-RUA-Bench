"""Command-line task with optional replay of the true simulated trajectory."""
import json
import select
import sys
from pathlib import Path
import mujoco as mj
from control import Lab
from harness import Config, run
from rua_bench import make_policy


def demo(args):
    if args.table and (args.primitive=='task' or (not args.live and args.policy in ('rgb','rules'))):
        raise SystemExit('--table requires a model and skill or step decisions')
    if args.listen_stop:
        print('Press Enter to stop. Closing stdin also stops the simulation.', flush=True)
    def cancelled():
        return args.listen_stop and bool(select.select([sys.stdin],[],[],0)[0])
    lab = Lab(multi=True)
    if args.live:
        from live_rua import watch
        return watch(lab,args,cancelled)
    if args.paused or args.autostart:
        raise SystemExit('--paused and --autostart require --live')
    frames = []
    def save(phase,l):
        if args.video and l.sonic.steps%2 == 0:
            frames.append((phase,l.d.time,l.d.qpos.copy(),l.d.qvel.copy(),
                           l.score,l.contacts.copy(),l.released))
    with mj.Renderer(lab.m,360,640) as renderer:
        result=run(lab,renderer,make_policy(args.policy),args.instruction,args.seed,
                   config=Config(primitive=args.primitive),table=args.table,
                   fault=args.disturbance or ('drop' if args.fault else 'none'),
                   budget=args.attempts,on_tick=save,cancelled=cancelled)
    out=Path('tmp/harness')
    out.mkdir(exist_ok=True)
    result['strategy']=args.policy
    # Keep custom user text out of saved logs.
    result['video_requested']=args.video and bool(frames)
    (out/'demo.json').write_text(json.dumps(result,indent=2,ensure_ascii=False))
    for row in result['attempts']:
        print('trial',row['trial'],row.get('action','-'),row.get('selected','stop'),
              row.get('cause',''),row.get('recovery',row.get('source','')))
    print('landed',result['landed'],'inference_s',round(result['inference_s'],2))
    print('halt',result['halt'],'sim_s',result['sim_s'],'model_calls',result['model_calls'])
    if args.video and not frames:
        print('No physical frames. No video written.')
    if args.video and frames:
        from main import record
        with record(lab,True,'harness/demo') as (ui, stream):
            ui.task_name=args.policy.upper()+ '   '+args.primitive.upper()
            for phase,t,q,v,score,contact,released in frames:
                # Only the renderer is replayed here. All scoring is complete.
                lab.d.qpos[:]=q
                lab.d.qvel[:]=v
                lab.d.time=t
                mj.mj_forward(lab.m,lab.d)
                lab.score,lab.contacts,lab.released=score,contact,released
                ui.draw(phase)
                pixels=ui.pixels()
                stream.send(pixels)
            for _ in range(20):
                stream.send(pixels)
            from PIL import Image
            Image.fromarray(pixels).save(out/'demo.png')
        print('Video saved to tmp/harness/demo.mp4. Use --live for interactive simulation.')
