"""Tabletop task definitions, motion extensions and physical acceptance criteria."""
import numpy as np
from multitask import Judge, NAMES
from recovery import on_table
from intent import explicit_color, votes
from scene import BALL

TASKS={'bin':'放入桶内','lift':'提起保持','return':'提起放回','shift':'桌面移位'}
COLORS={'red':'红色','white':'白色'}
PRESETS=tuple((task,color) for task in TASKS for color in COLORS)
EXTRA={'Hold':('H','保持举起'),'Shift':('D','移到桌面新位置上方'),
       'Lower':('B','轻放到桌面'),'Release':('O','松开'),'Withdraw':('W','抬手离开')}
SKILLS={'lift':('H','举起并保持一秒'),'return':('B','放回原位并松开'),
        'shift':('D','移到桌面靠近机器人一侧并松开')}


def instruction(task,color):
    return f"把{COLORS[color]}纸团"+{'bin':'放进桶里。','lift':'举起并保持一秒。','return':'举起再放回原位。',
                                  'shift':'移到桌面靠近机器人的一侧。'}[task]


def extend_plan(plan,task):
    if task=='bin':
        return plan
    lift=plan[3][1]
    if task=='lift':
        return plan[:4]+[('Hold',dict(lift,seconds=1.3))]
    x,y,z=plan[2][1]['xyz']
    extension=[]
    if task=='shift':
        x=float(BALL[0]-.068)
        extension.append(('Shift',dict(lift,xyz=[x,y,1.01],seconds=1.1)))
    lower=dict(lift,xyz=[x,y,z+.006],seconds=1.2)
    extension.extend([('Lower',lower),('Release',dict(lower,width_m=.122,seconds=.65)),
                      ('Withdraw',dict(lift,xyz=[x,y,1.01],width_m=.122,seconds=1.0))])
    return plan[:4]+extension


def shift_clear(obj,objects,plan):
    """Keep the destination on the circular support and clear of the other ball."""
    goal=np.array(plan[-3][1]['xyz'][:2])
    return (obj.xyz[0]-goal[0]>=.045 and np.linalg.norm(goal-BALL[:2])<=.110
            and all(np.linalg.norm(goal-v.xyz[:2])>=.105
                    for v in objects.values() if v.color!=obj.color))


class TaskJudge(Judge):
    def __init__(self,lab,task,text):
        super().__init__(lab)
        self.task=task
        self.requested=explicit_color(text)
        self.references=votes(text)
        self.phase=None
        self.metrics={}

    def resolve_request(self,objects):
        """Resolve relative references once, before the first policy choice."""
        if not self.references:
            return True
        colors={objects[key].color if key in objects else key for key in self.references}
        if len(colors)!=1 or not colors.issubset(NAMES):
            return False
        self.requested=colors.pop()
        return True

    def bind(self,color,plan):
        self.color=color
        self.held=self.settled=0
        self.lifted=False
        self.metrics={}
        if self.task in ('return','shift'):
            self.goal=np.array(plan[-3][1]['xyz'][:2])
            self.origin=self.lab.d.body(NAMES[color][0]).xpos[:2].copy()

    def update(self):
        super().update()
        if self.color is None:
            return
        lab=self.lab
        c=self.color
        if self.task=='bin':
            return
        pos=lab.d.body(NAMES[c][0]).xpos
        held=all(lab.contacts) and pos[2]>=.95
        if self.phase=='Lift' and held:
            self.lifted=True
        lab.score=50 if self.lifted else min(25,self.stage[c])
        if self.task=='lift':
            self.held=self.held+1 if self.phase=='Hold' and held else 0
            self.metrics=dict(held_steps=self.held,height_m=float(pos[2]))
            if self.lifted:
                lab.score=50+min(self.held,50)
            return
        if self.phase in ('Release','Withdraw'):
            distance=float(np.linalg.norm(pos[:2]-self.goal))
            moved=float(np.linalg.norm(pos[:2]-self.origin))
            travel_ok=moved>=.045 if self.task=='shift' else moved<=.030
            placed=(self.lifted and not any(lab.contacts) and on_table(lab,c)
                    and distance<=.030 and travel_ok)
            self.settled=self.settled+1 if placed else 0
            self.metrics=dict(goal_xy=self.goal.tolist(),error_m=distance,travel_m=moved,
                              stable_steps=self.settled)
            if self.lifted:
                lab.score=75+min(self.settled,25)

    def success(self):
        if not self.color or self.requested not in (None,self.color):
            return False
        if self.task=='bin':
            return self.landed()==[self.color]
        return (not self.landed() and self.lifted and
                (self.held>=50 if self.task=='lift' else self.settled>=25))


def rgb_choice(objects,text):
    """Live RGB receives a target color only. No inferred fallback to another ball."""
    color=explicit_color(text)
    matches=[side for side,obj in objects.items() if obj.color==color]
    return matches[0] if len(matches)==1 else 'S'


def extra_tools(task,level,plan):
    if level=='task':
        return {}
    if level=='skill':
        return {4:SKILLS[task][0]}
    tools={1:'A',2:'G',3:'U'}
    tools.update({i:EXTRA[phase][0] for i,(phase,_) in enumerate(plan) if i>=4})
    return tools


def extra_prompt(task,level,index,context,held,plan):
    if level=='skill':
        code,label=SKILLS[task]
        return (f'{context}。当前{held}。两指夹住 {code}，未夹住 S。{code}表示{label}，S表示停止。'
                f'只输出字母。查询：{held} 对应的代码是',code+'S')
    steps=[('L/R','靠近'),('A','对齐'),('G','闭爪'),('U','提起')]
    steps.extend(EXTRA[phase] for phase,_ in plan[4:])
    order='，'.join(f'{label} {code}' for code,label in steps)
    choices=''.join(code for code,_ in steps[1:])+'S'
    return (f'{context}。当前{held}。动作顺序为{order}。已完成{steps[index-1][1]}。'
            '选下一动作，无法继续则停止 S。只输出一个字母。',choices)
