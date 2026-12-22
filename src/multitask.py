"""Two-object paper task. Physical outcomes are computed independently of decisions."""
from dataclasses import asdict
from time import perf_counter
import numpy as np
import mujoco as mj
from scene import BIN, R, INNER
from planning import commands
from task import motion
from perception import DetectionError, capture
from rua_policy import choose, candidates, Hybrid

NAMES = {'red':('red','ball_red'), 'white':('paper','ball')}


class Judge:
    def __init__(self, lab):
        self.lab = lab
        self.stage = dict.fromkeys(NAMES,0)
        self.color = None
        self.by_color = {}
        self.streak = dict.fromkeys(NAMES,0)
        self.release = dict.fromkeys(NAMES,False)
        self.fingers = [lab.m.geom('left_'+name).id for name in ('outer','inner')]
        self.base = lab.m.geom('bin_bottom').id
        self.ids = {color:lab.m.geom(g).id for color,(_,g) in NAMES.items()}

    def update(self):
        d = self.lab.d
        for color,(name,_) in NAMES.items():
            p = d.body(name).xpos
            ball = self.ids[color]
            touching = {int(g) for c in d.contact if ball in c.geom for g in c.geom}
            contact = [f in touching for f in self.fingers]
            self.by_color[color] = contact
            over = np.linalg.norm(p[:2]-BIN[:2]) < INNER-R
            score = self.stage[color]
            if any(contact):
                score = max(score,25)
            if all(contact) and p[2]>.920:
                score = max(score,50)
                if over:
                    score = max(score,75)
            if score >= 75:
                if not any(contact) and self.lab.grip>.05 and over and p[2]>BIN[2]:
                    self.release[color] = True
                if self.release[color] and over and self.base in touching and p[2]<BIN[2]-R:
                    self.streak[color] += 1
                else:
                    self.streak[color] = 0
                score=100 if self.streak[color]>=20 else 75
            self.stage[color] = score
        # A finger on each of two different balls is never one stable grasp.
        self.lab.contacts = (self.by_color[self.color] if self.color else
                             max(self.by_color.values(),key=sum))
        self.lab.score = self.stage[self.color] if self.color else max(self.stage.values())
        self.lab.released = any(self.release.values())

    def landed(self):
        return [k for k,v in self.stage.items() if v==100]


def episode(lab, renderer, policy, instruction, seed, *, fault=False, budget=2, on_tick=None):
    """No expected label is passed into execution. One failed grasp permits one new decision."""
    if not lab.multi or budget not in (1,2) or not 0<len(instruction)<=256:
        raise ValueError('expected two-object simulation, 1-2 attempts and a short instruction')
    lab.reset(seed)
    judge = Judge(lab)
    start = perf_counter()
    log = dict(seed=seed, instruction=instruction, policy=getattr(policy,'model',policy),
               fault=fault, budget=budget, attempts=[], inference_s=0., decision_s=0.)
    def tick(phase):
        judge.update()
        if on_tick:
            on_tick(phase, lab)
    def run(phase, cmd):
        for _ in motion(lab, cmd):
            tick(phase)

    for _ in range(50):
        lab.tick()
        tick('Stand')
    log['initial_m'] = {c:lab.d.body(n).xpos.tolist() for c,(n,_) in NAMES.items()}
    previous = None
    for k in range(budget):
        rgb, calibration = capture(lab, renderer)
        row = dict(trial=k+1)
        log['attempts'].append(row)
        t0 = perf_counter()
        try:
            objects = candidates(rgb,calibration)
        except DetectionError as exc:
            row.update(action='S',error=str(exc))
            break
        row['objects'] = {side:asdict(obj) for side,obj in objects.items()}
        t1 = perf_counter()
        before = policy.model_calls if isinstance(policy,Hybrid) else 0
        action = choose(policy,instruction,objects,rgb,previous)
        elapsed = perf_counter()-t1
        log['decision_s'] += perf_counter()-t0
        row['model_called'] = policy.model_calls > before if isinstance(policy,Hybrid) else callable(policy)
        if row['model_called']:
            log['inference_s'] += elapsed
        row.update(action=action, policy_s=elapsed)
        if action=='S':
            break
        obj = objects[action]
        judge.color=obj.color
        row['selected'] = obj.color
        # Same geometry rule and bounded movement primitives for every policy.
        plan = list(commands(obj.xyz, inward=True))
        if obj.xyz[1] < .105:
            for _,cmd in plan[:4]:
                cmd['xyzw'] = [0.,0.,float(np.sin(-.10)),float(np.cos(-.10))]
        row['yaw'] = 2*float(np.arcsin(plan[0][1]['xyzw'][2]))
        row['drop_injected'] = bool(fault and k==0)
        for phase, cmd in plan:
            # Reproducible actuator failure, preserving physics and camera state.
            if row['drop_injected'] and phase=='Grasp':
                cmd = dict(cmd,width_m=.122)
            run(phase,cmd)
            if phase in ('Grasp','Lift'):
                row[phase] = lab.contacts.copy()
                if not all(lab.contacts):
                    row['miss'] = phase
                    break
        if 'miss' not in row or k+1==budget:
            break
        # Physically open and retreat. Do not reset pose, object or policy history.
        run('Open',dict(plan[1][1],seconds=.35,width_m=.122))
        run('Retreat',dict(plan[0][1],seconds=1.2))
        previous = dict(action=action, feedback='夹爪未夹住，两指没有同时接触纸团')
        row['retreat_s'] = float(lab.d.time)
    log.update(stages=judge.stage, landed=judge.landed(), sim_s=round(lab.d.time,3),
               physical_steps=lab.sonic.steps, wall_s=perf_counter()-start,
               min_pelvis_m=float(lab.min_z))
    return log
