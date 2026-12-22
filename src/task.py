"""Single-action RUA API and reproducible world-coordinate demonstration."""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from scene import BALL, BIN
from planning import commands


def observation(lab):
    d = lab.d
    tcp = d.site('left_tcp')
    return dict(sim_s=round(d.time,4),pelvis_xyz=d.qpos[:3].tolist(),pelvis_wxyz=d.qpos[3:7].tolist(),
                q_rad=d.qpos[lab.iq].tolist(),dq_rad_s=d.qvel[lab.iv].tolist(),
                left_tcp_world=tcp.xpos.tolist(),
                left_tcp_xyzw=Rotation.from_matrix(tcp.xmat.reshape(3,3)).as_quat().tolist(),
                aperture_m=float(sum(d.joint(side).qpos[0] for side in ['left_outer','left_inner'])),
                left_contact=lab.contacts,score=lab.score)


def truth(lab):
    return dict(paper_xyz=lab.d.body('paper').xpos.tolist(),bin_xyz=BIN.tolist(),
                min_pelvis_m=float(lab.min_z),sonic_steps=lab.sonic.steps)


def motion(lab,cmd):
    """Generator yields once per 20 ms tick, retaining low-level state."""
    if not isinstance(cmd,dict) or cmd.get('op')!='move' or set(cmd)!={
            'op','frame','xyz','xyzw','width_m','seconds'}:
        raise ValueError('expected move with frame, xyz, xyzw, width_m, seconds')
    frame=cmd['frame']
    if frame not in ('world','pelvis'):
        raise ValueError('unknown frame')
    xyz=np.asarray(cmd['xyz'],dtype=float)
    quat=np.asarray(cmd['xyzw'],dtype=float)
    width,secs=float(cmd['width_m']),float(cmd['seconds'])
    if (xyz.shape!=(3,) or quat.shape!=(4,) or not np.isfinite(xyz).all() or
            not .999 <= np.linalg.norm(quat) <= 1.001 or not .006<=width<=.126 or not .2<=secs<=5):
        raise ValueError('invalid pose, aperture or duration')
    d=lab.d
    goal=Rotation.from_quat(quat)
    if frame=='pelvis':
        pelvis=d.body('pelvis')
        rot=Rotation.from_matrix(pelvis.xmat.reshape(3,3))
        xyz=pelvis.xpos + rot.apply(xyz)
        goal=rot*goal
    if np.any(xyz<[.10,-.06,.55]) or np.any(xyz>[.56,.59,1.23]):
        raise ValueError('outside simulation workspace')
    tcp=d.site('left_tcp')
    start=tcp.xpos.copy()
    r0=Rotation.from_matrix(tcp.xmat.reshape(3,3))
    delta=(goal*r0.inv()).as_rotvec()
    n=round(secs*50)
    for i in range(n):
        u=min(1.,(i+1)/(.8*n))
        u=u*u*(3-2*u)
        lab.tick(start+u*(xyz-start),(Rotation.from_rotvec(u*delta)*r0).as_matrix(),width/2)
        yield observation(lab)


def baseline(lab,close=True,select=None,*,inward=False):
    # Reachable high stand. Open fingers for a controlled negative example.
    for _ in range(50):
        lab.tick()
        yield 'Stand',observation(lab)
    target = BALL if select is None else select()
    for phase, cmd in commands(target, close, inward=inward):
        for state in motion(lab,cmd):
            yield phase,state


def serve(lab):
    """Local JSONL, no subprocess, model, or network. Physics pauses between requests."""
    import sys
    camera=None
    try:
        for line in sys.stdin:
            try:
                cmd=json.loads(line)
                if not isinstance(cmd,dict):
                    raise ValueError('JSON object required')
                op=cmd.get('op')
                if op=='quit':
                    break
                if op=='reset':
                    lab.reset(cmd.get('seed'))
                    for _ in range(50):
                        lab.tick()
                elif op=='move':
                    for _ in motion(lab,cmd):
                        pass
                elif op not in ('observe','camera'):
                    raise ValueError('unknown op')
                result=observation(lab)
                if op=='camera':
                    from PIL import Image
                    import mujoco as mj
                    if camera is None:
                        camera=mj.Renderer(lab.m,360,640)
                    from perception import capture
                    result['images']={}
                    result['calibration']={}
                    for name in ('head','wrist'):
                        rgb, cal = capture(lab,camera,name)
                        result['calibration'][name]=vars(cal)
                        path=Path('tmp')/(name+'.png')
                        Image.fromarray(rgb).save(path)
                        result['images'][name]=str(path)
                print(json.dumps(result,allow_nan=False),flush=True)
            except (ValueError,TypeError,OverflowError,RuntimeError) as exc:
                print(json.dumps(dict(error=str(exc))),flush=True)
    finally:
        if camera is not None:
            camera.close()
