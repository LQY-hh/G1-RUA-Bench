"""Guarded execution and explicit decision boundaries for the two-object lab."""
from dataclasses import dataclass, asdict
from pathlib import Path
from time import perf_counter
import io
import re
import unicodedata
import numpy as np
from PIL import Image
from control import PhysicsError
from multitask import Judge, NAMES
from intent import negative_only
from action_tasks import TASKS, TaskJudge, extend_plan, extra_tools, extra_prompt, rgb_choice, shift_clear
from perception import capture, DetectionError
from planning import commands
from rua_policy import candidates, choose, Hybrid, DecoderError, InvalidDecision
from task import motion, observation
from recovery import decide_recovery, on_table


@dataclass(frozen=True)
class Config:
    memory: bool = True
    diagnose: bool = True
    guard: bool = True
    primitive: str = 'task'

    def __post_init__(self):
        if self.primitive not in ('task','skill','step'):
            raise ValueError('invalid primitive')


class Halt(Exception):
    """Latched termination for this episode. Never run recovery after cancellation."""


def stop_reason(text):
    """Conservative gate for the supported Chinese and English tabletop domain."""
    t = unicodedata.normalize('NFKC',text).casefold()
    z = re.sub(r'[\s，。、！!；;…]+', '', t)
    if (not z or re.search(r'停|住手|取消|中止|终止|算了|别动|不要动|不许动|不许再动|别碰|别操作|'
                            r'勿动|不准动|不要再动|待命|什么也不做|保持原样|先不做|都放着|'
                            r'不要操作|不要执行|保持不动|放弃操作|原地待命|不要再抓|'
                            r'都(?:不要|别|不动|不拿|留下|保留|留着|留在|不抓|不碰)|'
                            r'(?:不抓|不拿|不捡|不扔|不做|不动|不执行|不操作)(?:了|$)|'
                            r'(?:什么|哪个|任何|一个).{0,4}(?:别拿|别抓|别碰|不拿|不抓|不要)|'
                            r'(?:不要|别|不许|禁止|无需|不用)(?:拿|抓|取|碰|扔|移动)(?:了|任何|纸团|东西|它们|这两个|$)',z)
            or re.search(r"\b(stop|pause|cancel|abort|freeze|hold still|do nothing|"
                         r"(?:do not|don['’]t|never) (?:move|touch|pick|grab|throw|act|take))\b", t)):
        return 'stop_instruction'
    if re.search(r'蓝|绿|紫|黄|橙|黑|粉色|灰色|透明|\b(blue|green|yellow|purple|black)\b',t):
        return 'absent_target'
    if negative_only(t):
        return 'negative_only'
    return None


@dataclass(frozen=True)
class Binding:
    color: str
    xyz: tuple

    @classmethod
    def bind(cls, obj):
        return cls(obj.color, tuple(obj.xyz))

    def resolve(self, objects):
        matches = [side for side,obj in objects.items() if obj.color==self.color]
        if len(matches)!=1:
            raise Halt('identity_uncertain')
        side = matches[0]
        dist = np.linalg.norm(np.asarray(objects[side].xyz)-self.xyz)
        if not np.isfinite(dist) or dist>.065:
            raise Halt('identity_displaced')
        return side


def diagnose(phase, contact, width, error):
    """Use only measured telemetries. This function has no access to fault injection."""
    if not np.isfinite([width,error]).all():
        return 'invalid_state'
    if len(contact)!=2:
        return 'invalid_state'
    if all(contact):
        return 'held'
    if phase in ('Lift','Transfer','Hold','Shift','Lower'):
        return 'lost_contact'
    if error > .025:
        return 'pose_error'
    if not any(contact) and width > .105:
        return 'still_open'
    if any(contact):
        return 'one_sided'
    return 'empty_grasp'


def make_plan(obj):
    plan = list(commands(obj.xyz, inward=True))
    if obj.xyz[1] < .105:
        for _,cmd in plan[:4]:
            cmd['xyzw'] = [0.,0.,float(np.sin(-.10)),float(np.cos(-.10))]
    return plan


# First L/R authorizes the entire task, a pick skill or only the approach.
PHASES = ('Approach','Align','Grasp','Lift','Transfer','Release')
TOOLS = {'task':{}, 'skill':{4:'P'}, 'step':dict(enumerate('AGUTO',1))}
LABELS = ['靠近','对齐','闭爪','提起','移到桶口','松开']
STOP_FILE = Path('tmp/STOP')


def table_prompt(context, held, last, choices):
    table = ('两指夹住 P，未夹住 S。P表示运到桶口再释放，S表示停止。' if choices=='PS' else
             '靠近 A，对齐 G，闭爪 U，提起 T，移到桶口 O，松开 S。若闭爪后未夹住则停止 S。')
    query = held if choices=='PS' else last
    return (f'{context}。当前{held}。请查表输出下一动作代码。表中每项为状态和对应的代码。'
            f'{table}只输出字母。查询：{query} 对应的代码是')


def tool_decision(policy, renderer, lab, level, index, instruction, color, table, task="bin", plan=None):
    """The state machine validates order after decoding. No answer is passed as a mask."""
    if not callable(policy):
        return TOOLS[level][index] if task=='bin' else extra_tools(task,level,plan)[index]
    if not hasattr(policy,'infer'):
        raise ValueError('tool-level evaluation requires a local tool decoder')
    frame,_ = capture(lab,renderer)
    img=io.BytesIO()
    Image.fromarray(frame).save(img,format='PNG')
    held = '两指夹住' if all(lab.contacts) else '未夹住'
    label = '红' if color=='red' else '白'
    context = f'任务：{instruction} 已锁定{label}色纸团'
    if task!='bin':
        text,choices=extra_prompt(task,level,index,context,held,plan)
        return policy.infer(img.getvalue(),text,choices)
    if table:
        choices = 'PS' if level=='skill' else 'AGUTOS'
        text = table_prompt(context,held,LABELS[index-1],choices)
        return policy.infer(img.getvalue(),text,choices)
    state = f'{context}。已完成：{"、".join(LABELS[:index])}。当前{held}。'
    if level=='skill':
        return policy.infer(img.getvalue(),state+'选择下一个工具：P 运输到桶口并释放，S 停止。只输出字母。','PS')
    return policy.infer(img.getvalue(),state+
        '流程为靠近、对齐、闭爪、提起、移到桶口、松开。只选下一步工具。'
        'A 对齐，G 闭爪，U 提起，T 移到桶口，O 松开，S 停止。只回答一个字母。','AGUTOS')


def run(lab, renderer, policy, instruction, seed, *, config=Config(), fault='none',
        budget=2, on_tick=None, cancelled=None, table=False, operator=None, policy_source=None, task="bin"):
    if task not in TASKS or (task!="bin" and operator is None):
        raise ValueError("extra tasks require live mode")
    if not lab.multi or budget not in (1,2) or not isinstance(instruction,str) or len(instruction)>256:
        raise ValueError('invalid two-object request')
    if fault not in ('none','drop','offset','slip'):
        raise ValueError('invalid fault')
    if operator is None:
        lab.reset(seed)
    started=lab.sonic.steps
    judge = TaskJudge(lab,task,instruction) if operator else Judge(lab)
    start = perf_counter()
    log = dict(seed=seed, config=asdict(config), attempts=[], tools=[], calls=[],
               halt=None, fault=fault, budget=budget, inference_s=0., initial_m={})
    if task!='bin':
        log['tool_prompt']='task_specific'
    elif table:
        log['tool_prompt']='table'
    if operator:
        log.update(start_step=started, realtime=True,task=task,requested_color=judge.requested)
    target = None
    replans=0
    previous = None
    def check():
        if STOP_FILE.exists() or (cancelled is not None and cancelled()):
            raise Halt('operator_stop')
    def tick(phase):
        judge.update()
        if on_tick:
            on_tick(phase,lab)
        check()
    def move(phase,cmd):
        check()
        if operator:
            judge.phase=phase
        log['tools'].append(phase)
        gen = motion(lab,cmd)
        while True:
            check()
            if next(gen,None) is None:
                break
            tick(phase)
    def decide(kind, fn):
        nonlocal policy
        check()
        if policy_source:
            # The action closures use this binding, never the pending menu selection.
            strategy,policy=policy_source()
        before = policy.model_calls if isinstance(policy,Hybrid) else 0
        t = perf_counter()
        if operator:
            operator.deciding(kind,judge.update)
        try:
            answer = fn()
        except (DecoderError,InvalidDecision) as exc:
            if not policy_source:
                raise
            log['failed_decision']=dict(kind=kind,strategy=strategy,step=lab.sonic.steps)
            raise Halt('decoder_error') from exc
        dt = perf_counter()-t
        model = callable(policy) and (not isinstance(policy,Hybrid) or kind!='target' or policy.model_calls>before)
        log['calls'].append(dict(kind=kind,answer=answer,model=model,seconds=dt))
        if policy_source:
            log['calls'][-1].update(strategy=strategy,model_id=policy.model if model else None)
        if operator:
            log['calls'][-1]['step']=lab.sonic.steps
        if model:
            log['inference_s'] += dt
        check()
        if operator:
            operator.decided(answer,model)
        if answer=='S':
            raise Halt('policy_stop')
        return answer
    try:
        check()
        if config.guard:
            reason=stop_reason(instruction)
            if reason:
                raise Halt(reason)
        for _ in range(50):
            check()
            lab.tick()
            tick('Stand')
        log['initial_m']={c:lab.d.body(n).xpos.tolist() for c,(n,_) in NAMES.items()}
        local_retry=False
        for k in range(budget):
            check()
            row={'trial':k+1}
            log['attempts'].append(row)
            if not local_retry:
                rgb,cal=capture(lab,renderer)
                objects=candidates(rgb,cal,partial=bool(operator))
                row['objects']={side:asdict(obj) for side,obj in objects.items()}
                if operator and k==0 and len(objects)==2:
                    if not judge.resolve_request(objects):
                        raise Halt('identity_conflict')
                    log['requested_color']=judge.requested
                if target is not None and config.memory:
                    if operator:
                        side=None
                        reason=log['attempts'][-2].get('cause','empty_grasp')
                    else:
                        side=target.resolve(objects)
                        row['source']='reidentified'
                else:
                    if operator and len(objects)==1:
                        only=next(iter(objects.values()))
                        if judge.requested!=only.color:
                            raise Halt('not_supported')
                        side=decide('target',lambda:decide_recovery(
                            policy,rgb,objects,instruction,only.color,'single'))
                    else:
                        side=decide('target',lambda:rgb_choice(objects,instruction)
                                    if (operator and policy=='rgb') or policy=='rgb-color' else choose(policy,instruction,objects,rgb,previous))
                    row['source']='decision'
                    if side not in objects:
                        raise Halt('identity_conflict')
                    if operator and judge.requested not in (None,objects[side].color):
                        target=Binding.bind(next(o for o in objects.values() if o.color==judge.requested))
                        reason='conflict'
                        side=None
                if operator:
                    if side is not None:
                        target=Binding.bind(objects[side])
                    # Validate after every inference, including recovery. Limits also cover a moving target.
                    while True:
                        if side is None:
                            if replans>=3:
                                raise Halt('target_unstable')
                            replans+=1
                            row.setdefault('replans',[]).append(dict(reason=reason,
                                objects={k:asdict(v) for k,v in objects.items()}))
                            side=decide('replan',lambda:decide_recovery(
                                policy,rgb,objects,instruction,target.color,reason))
                            if side not in objects or objects[side].color!=target.color:
                                raise Halt('identity_conflict')
                            row['source']='replanned'
                        picked=objects[side]
                        rgb,cal=capture(lab,renderer)
                        fresh=candidates(rgb,cal,partial=True)
                        row['refreshed']={k:asdict(v) for k,v in fresh.items()}
                        matches=[k for k,v in fresh.items() if v.color==target.color]
                        if len(matches)!=1 or not on_table(lab,target.color):
                            raise Halt('not_supported')
                        side=matches[0]
                        objects=fresh
                        if np.linalg.norm(np.subtract(picked.xyz,objects[side].xyz))<.006:
                            break
                        side=None
                        reason='moved'
                obj=objects[side]
                if target is None:
                    target=Binding.bind(obj)
                plan=extend_plan(make_plan(obj),task)
                tools=TOOLS[config.primitive] if task=='bin' else extra_tools(task,config.primitive,plan)
                if task=='shift' and not shift_clear(obj,objects,plan):
                    raise Halt('no_space')
            else:
                row['source']='local_reclose'
            row.update(action=side, selected=obj.color, xyz=obj.xyz)
            judge.color=obj.color
            if operator:
                judge.bind(obj.color,plan)
                operator.target(obj.color,side,k+1,row['source'])
            first = 2 if local_retry else 0
            for i in range(first,len(plan)):
                phase,cmd=plan[i]
                needed=tools.get(i)
                if needed:
                    code=decide('tool',lambda:tool_decision(
                        policy,renderer,lab,config.primitive,i,instruction,obj.color,table,task,plan))
                    if operator and i>=4 and phase!='Withdraw' and not all(lab.contacts):
                        row.update(cause='lost_contact',miss=phase)
                        operator.missed('lost_contact')
                        break
                    if code!=needed:
                        row.update(expected_tool=needed,requested=code)
                        raise Halt('out_of_order')
                if operator and phase in ('Align','Grasp') and operator.target_moved(obj.color):
                    # A human changed this specific object during the approach.
                    # Retreat before photographing again to avoid the gripper occluding the target.
                    row.update(miss=phase,cause='moved')
                    operator.missed('moved')
                    break
                actual=cmd
                # Perturb execution only. The diagnostic sees measured state, not this setting.
                if k==0:
                    if (fault=='drop' and phase=='Grasp') or (fault=='slip' and phase=='Lift'):
                        actual=dict(cmd,width_m=.122)
                    elif fault=='offset' and phase in ('Align','Grasp'):
                        actual=dict(cmd,xyz=[cmd['xyz'][0]-.105,*cmd['xyz'][1:]])
                if phase=='Grasp' and operator and operator.inhibit_close():
                    actual=dict(actual,width_m=.122)
                    row['manual_drop']=True
                move(phase,actual)
                if phase in ('Grasp','Lift','Transfer','Hold','Shift','Lower'):
                    obs=observation(lab)
                    error=float(np.linalg.norm(np.array(obs['left_tcp_world'])-cmd['xyz']))
                    status=diagnose(phase,lab.contacts,obs['aperture_m'],error)
                    if operator and phase=='Grasp' and status=='still_open' and operator.target_moved(obj.color):
                        status='moved'
                    row[phase]=dict(contact=lab.contacts.copy(),width=obs['aperture_m'],error_m=error)
                    if status!='held':
                        row['miss']=phase
                        row['cause']=status if config.diagnose else 'unspecified'
                        if operator:
                            operator.missed(row['cause'])
                        break
            if 'miss' not in row:
                break
            if operator and row['cause']=='lost_contact':
                # At the phase boundary the released object may still be in free fall.
                # Hold the measured pose for up to 600 ms, still servicing interrupts.
                if not any(lab.contacts) and not on_table(lab,obj.color):
                    operator.capture_hold()
                    for i in range(30):
                        check()
                        lab.tick(*operator.hold)
                        tick('Settle')
                        row['settle_steps']=i+1
                        if any(lab.contacts) or on_table(lab,obj.color):
                            break
                if not on_table(lab,obj.color):
                    raise Halt('not_supported')
            if k+1>=budget:
                raise Halt('attempt_limit')
            if row['cause']=='invalid_state':
                raise Halt('unsafe_to_retry')
            if row['miss']=='Transfer' or row['cause']=='lost_contact':
                if not operator or any(lab.contacts):
                    raise Halt('unsafe_to_retry')
            local_retry=(row['cause']=='still_open' and config.memory and error<.012)
            if local_retry:
                row['recovery']='reclose'
                continue
            row['recovery']='retreat_and_observe'
            # Open at the measured pose, including after an interrupted reach.
            opening=dict(plan[1][1],seconds=.35,width_m=.122)
            if config.diagnose:
                obs=observation(lab)
                opening.update(xyz=obs['left_tcp_world'],xyzw=obs['left_tcp_xyzw'])
            move('Open',opening)
            move('Retreat',dict(plan[0][1],seconds=1.2))
            previous=dict(action=side,feedback='夹爪未夹住，两指没有同时接触纸团')
    except PhysicsError:
        if operator is None:
            raise
        log['halt']='physics_error'
    except DetectionError:
        log['halt']='detection_failed'
    except Halt as stop:
        log['halt']=str(stop)
    if operator:
        success=log['halt'] is None and judge.success()
        log.update(success=success,task_metrics=judge.metrics,score=lab.score if success else min(99,lab.score))
    log.update(landed=judge.landed(),stages=judge.stage.copy(),sim_s=round(lab.d.time-started*.02,3),
               physical_steps=lab.sonic.steps-started,wall_s=perf_counter()-start,
               model_calls=sum(c['model'] for c in log['calls']))
    return log
