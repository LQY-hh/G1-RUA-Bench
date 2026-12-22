"""Interactive G1 control. One thread owns both MuJoCo and the GLFW contexts."""
import json
from pathlib import Path
from time import monotonic
import glfw
import mujoco as mj
import numpy as np

from display import W,H
from control import PhysicsError
from studio_ui import Monitor
from interaction import BODIES,Handle
from harness import Config, Halt, STOP_FILE, run
from drive_monitor import DriveMonitor
from model_picker import ModelPicker, POLICIES, make_policy, available
from rua_policy import OfflineVLM
from action_tasks import PRESETS, TASKS, COLORS, instruction
from recovery import explicit_color

OUTPUT=Path('tmp/live')
PHASE={'Settle':'等待落稳','Replan':'模型重规划','Stand':'站稳','Decide':'视觉选物','Tool':'选择动作','Approach':'靠近',
       'Align':'对齐','Grasp':'闭爪','Lift':'提起','Transfer':'移至桶口',
       'Release':'松开','Open':'张爪','Retreat':'退回重定位','Reclose':'原地补夹',
       'Hold':'举起保持','Shift':'桌面移位','Lower':'轻放到桌面','Withdraw':'抬手离开'}
CAUSE={'moved':'目标已移动','pose_error':'末端偏位','empty_grasp':'空抓','one_sided':'单侧接触',
       'still_open':'夹爪未闭合','lost_contact':'物体滑落','invalid_state':'传感器异常'}
HALTS={'decoder_error':'推理失败 · M 换模型后按 R','model_missing':'本地模型缺失 · M 切换后按 R',
       'not_supported':'目标不在桌面','identity_conflict':'拒绝切换目标','target_unstable':'目标仍在移动','stop_instruction':'指令要求停手','absent_target':'缺少目标','negative_only':'未授权抓取',
       'operator_stop':'人工停止','policy_stop':'策略选择停止','attempt_limit':'已达尝试上限',
       'unsafe_to_retry':'停止搬运','out_of_order':'已拦截越序动作','identity_uncertain':'身份不确定',
       'identity_displaced':'目标位移过大','detection_failed':'未能定位目标'}
HALTS['no_space']='目标位置过近或被占用'
HALTS['physics_error']='物理状态异常 · 按 R 复位'
DIRECTIONS={glfw.KEY_UP:(1,0),glfw.KEY_DOWN:(-1,0),glfw.KEY_LEFT:(0,1),glfw.KEY_RIGHT:(0,-1)}
PULSE=.035


class Session:
    picker=None
    task='bin'
    preset=None

    def __init__(self,lab,ui,window,args,cancelled):
        self.lab,self.ui,self.window,self.args=lab,ui,window,args
        self.external_stop=cancelled
        self.fault=args.disturbance or ('drop' if args.fault else 'none')
        self.seed=args.seed
        self.picker=ModelPicker(args.policy)
        self.task=getattr(args,'task','bin')
        self.group=3
        self.markers=True
        self.preview=False
        self.speed=1.
        self.clean=False
        self.hand=glfw.create_standard_cursor(glfw.HAND_CURSOR)
        self.reset(args.paused)
        glfw.set_key_callback(window,self.key)
        glfw.set_scroll_callback(window,self.scroll)
        glfw.set_cursor_pos_callback(window,self.cursor)
        glfw.set_mouse_button_callback(window,self.mouse)
        glfw.set_window_focus_callback(window,lambda w,focus: None if focus else self.release())
        glfw.set_framebuffer_size_callback(window,self.resize)

    def reset(self,paused=False):
        if self.picker:
            self.picker.cursor=None
        self.bound_name=self.bound_policy=self.answer_source=None
        self.task_cursor=None
        self.final_score=None
        self.drives=None
        self.answers=[]
        self.replans=0
        self.paused=paused
        self.ready=True
        self.start=self.restart=self.stop=self.done=self.locked=self.step=False
        self.phase='Stand'
        self.status_final=''
        self.problem=False
        self.selection='等待选物'
        self.calls=0
        self.attempt=1
        self.history='无'
        self.decision=''
        self.planned_at=0
        self.planned_xyz=None
        self.push_color=self.preset or explicit_color(getattr(getattr(self,'args',None),'instruction','')) or 'red'
        self.picked_manually=False
        self.pending=self.drag=self.gesture=self.hover=None
        self.prev=(0.,0.)
        self.suppress=False
        self.manual=[]
        self.flash_until=0
        self.next_frame=0
        self.deadline=self.fps_start=monotonic()
        self.fps=self.frames=0
        self.retry=False
        self.hold=()
        self.judge_update=None
        self.inference_steps=0

    @property
    def instruction(self):
        return instruction(self.task,self.preset) if self.preset else self.args.instruction

    @property
    def status(self):
        if self.locked:
            return self.status_final
        if self.paused:
            return '物理已暂停'
        if self.ready:
            return '自由场景 · 可拖动纸团'
        if self.done:
            return self.status_final
        if self.phase=='Replan':
            name=POLICIES[self.bound_name][0] if self.bound_name else ''
            return f'重规划 {self.replans} · {name}'
        if self.phase in ('Decide','Tool'):
            return '决策中 · '+POLICIES[self.bound_name][0] if self.bound_name else '决策中'
        return '执行中   /   第 %d 次'%self.attempt

    @property
    def mode(self):
        return {'drop':'闭爪失效','offset':'定位偏移','slip':'提起滑落','none':'无'}[self.fault]

    @property
    def action(self):
        if self.ready:
            return '待命'
        if self.done:
            return '已停止' if self.locked else '任务结束'
        if self.phase=='Transfer' and self.decision=='P':
            return '搬运'
        return PHASE[self.phase]

    @property
    def disturbance(self):
        state='方向键轻推 · C 换球'
        if self.drag:
            state='鼠标施力中' if not self.paused else '拖动后按单步或继续'
        elif self.pending:
            state='待施加外力'
        elif monotonic()<self.flash_until:
            state='已施加外力'
        return COLORS[self.push_color]+'  ·  '+state+('  /  跳过闭爪' if self.suppress else '')

    def release(self):
        if self.drag:
            self.manual.append(dict(step=self.lab.sonic.steps,release=self.drag.color,
                                    end_m=self.lab.d.body(self.drag.name).xpos.tolist()))
        self.drag=self.gesture=None

    def resize(self,win,w,h):
        self.release()
        self.next_frame=0

    def select_view(self,index):
        self.release()
        self.ui.active=index
        self.next_frame=0

    def request_stop(self):
        self.task_cursor=None
        if self.picker:
            self.picker.cursor=None
        self.release()
        self.stop=True
        self.start=False

    def action_key(self,key):
        self.next_frame=0
        if key=='stop':
            self.request_stop()
            return
        if key=='models':
            self.release()
            self.clean=False
            self.task_cursor=None
            self.picker.toggle()
            return
        if key=='tasks':
            if self.ready or self.done:
                self.release()
                self.clean=False
                self.picker.cursor=None
                color=explicit_color(self.instruction) or 'red'
                self.task_cursor=PRESETS.index((self.task,color)) if self.task_cursor is None else None
            return
        if key.startswith('preset'):
            if self.task_cursor is not None and (self.ready or self.done):
                self.task,self.preset=PRESETS[int(key[6:])]
                self.task_cursor=None
                self.push_color=self.preset
                self.picked_manually=False
                if self.done:
                    self.restart=True
            return
        if key.startswith('option'):
            self.picker.select(int(key[6:]))
            return
        if key.startswith('group'):
            self.group=int(key[-1])
            self.preview=False
            return
        if key=='detail':
            self.preview=not self.preview
            return
        if key=='reset' or key=='reset_done' or key=='new':
            if key=='new':
                self.seed=(self.seed+1)%4294967296
            self.restart=True
        elif key=='markers':
            self.markers=not self.markers
        elif key=='clean':
            self.clean=not self.clean
        elif key=='cam_preview':
            self.select_view(self.ui.preview)
        elif key.startswith('cam'):
            self.select_view(int(key[-1]))
        elif key=='home':
            self.ui.home()
            self.select_view(0)
        elif key.startswith('rate'):
            self.speed=(.25,.5,1.)[int(key[-1])]
            self.deadline=monotonic()
        elif self.locked:
            return
        elif key=='pause':
            self.paused=not self.paused
            self.step=False
            self.deadline=monotonic()
        elif key=='step':
            self.paused=self.step=True
        elif key=='start' and self.ready:
            self.start=True
            self.step=self.paused=False
        elif key=='fault' and self.ready:
            faults=('none','offset','drop','slip')
            self.fault=faults[(faults.index(self.fault)+1)%len(faults)]

    def key(self,win,k,scan,act,mods):
        if act not in (glfw.PRESS,glfw.REPEAT):
            return
        self.next_frame=0
        if k==glfw.KEY_F12:
            self.request_stop()
            return
        if act==glfw.REPEAT:
            return
        if k==glfw.KEY_M:
            self.action_key('models')
            return
        if k==glfw.KEY_T:
            self.action_key('tasks')
            return
        if self.task_cursor is not None:
            if k==glfw.KEY_ESCAPE:
                self.task_cursor=None
                return
            if k in (glfw.KEY_UP,glfw.KEY_DOWN):
                self.task_cursor=(self.task_cursor+(1 if k==glfw.KEY_DOWN else -1))%len(PRESETS)
                return
            if k in (glfw.KEY_ENTER,glfw.KEY_KP_ENTER):
                self.action_key('preset'+str(self.task_cursor))
                return
            if k not in (glfw.KEY_X,glfw.KEY_R,glfw.KEY_SPACE):
                return
        if self.picker and self.picker.cursor is not None:
            if k==glfw.KEY_ESCAPE:
                self.picker.cursor=None
                return
            if k in (glfw.KEY_UP,glfw.KEY_DOWN):
                self.picker.move(1 if k==glfw.KEY_DOWN else -1)
                return
            if k in (glfw.KEY_ENTER,glfw.KEY_KP_ENTER):
                self.picker.select(self.picker.cursor)
                return
            if k not in (glfw.KEY_X,glfw.KEY_R,glfw.KEY_SPACE):
                return
        keys={glfw.KEY_R:'reset',glfw.KEY_N:'new',glfw.KEY_H:'home',glfw.KEY_SPACE:'pause',
              glfw.KEY_ENTER:'start',glfw.KEY_PERIOD:'step',glfw.KEY_X:'stop',glfw.KEY_V:'clean',glfw.KEY_J:'markers'}
        if k==glfw.KEY_ESCAPE:
            glfw.set_window_should_close(win,True)
        elif k in keys:
            self.action_key(keys[k])
        elif k==glfw.KEY_TAB:
            self.select_view((self.ui.active+1)%4)
        elif glfw.KEY_1<=k<=glfw.KEY_4:
            self.select_view(k-glfw.KEY_1)
        elif self.locked:
            return
        elif k==glfw.KEY_C:
            self.picked_manually=True
            self.push_color='white' if self.push_color=='red' else 'red'
        elif k==glfw.KEY_F and not self.done:
            self.suppress=not self.suppress
        elif k in DIRECTIONS:
            self.pending=(self.push_color,DIRECTIONS[k])

    def coords(self,x,y):
        w,h=glfw.get_window_size(self.window)
        return x*self.ui.w/max(w,1),y*self.ui.h/max(h,1)

    def mouse(self,win,button,act,mods):
        if act==glfw.RELEASE:
            self.release()
            return
        x,y=self.coords(*glfw.get_cursor_pos(win))
        self.press(x,y,button,mods)

    def press(self,x,y,button,mods):
        self.next_frame=0
        self.prev=x,y
        what=self.ui.button_at(x,y)
        if self.task_cursor is not None and not (what=='tasks' or (what and what.startswith('preset'))):
            self.task_cursor=None
            if what not in ('models','stop','reset','pause','step'):
                return
        if self.picker and self.picker.cursor is not None and not (
                what=='models' or (what and what.startswith('option'))):
            self.picker.cursor=None
            if what not in ('tasks','stop','reset','pause','step'):
                return
        if what:
            if button==glfw.MOUSE_BUTTON_LEFT:
                self.action_key(what)
            return
        p=self.ui.projection
        if not p or not (p.x<=x<p.x+p.w and p.y<=y<p.y+p.h):
            return
        if button==glfw.MOUSE_BUTTON_LEFT:
            color=p.hit(self.lab,x,y)
            if color and not self.locked:
                # Occluded balls must not be draggable through the bucket wall or torso.
                ids=[np.zeros(1,dtype=np.int32) for _ in range(3)]
                picked=mj.mjv_select(self.lab.m,self.lab.d,self.ui.opt,p.w/p.h,(x-p.x)/p.w,
                                     1-(y-p.y)/p.h,self.ui.scene,np.zeros(3),*ids)
                if picked!=self.lab.m.body(BODIES[color]).id:
                    color=None
            if color and not self.locked:
                self.push_color=color
                self.picked_manually=True
                self.drag=Handle(self.lab,color,p,x,y,bool(mods&glfw.MOD_SHIFT))
                self.manual.append(dict(step=self.lab.sonic.steps,drag=color,vertical=self.drag.vertical,
                                        start_m=self.drag.anchor.tolist()))
                return
        if self.ui.active==0:
            self.gesture='orbit' if button==glfw.MOUSE_BUTTON_LEFT else 'pan'

    def scroll(self,win,dx,dy):
        if self.task_cursor is not None or (self.picker and self.picker.cursor is not None):
            return
        if self.ui.active==0 and not self.drag:
            self.ui.cam.distance=np.clip(self.ui.cam.distance*np.exp(-dy*.12),.22,6.)
            self.next_frame=0

    def cursor(self,win,x,y):
        self.motion(*self.coords(x,y))

    def motion(self,x,y):
        dx,dy=x-self.prev[0],y-self.prev[1]
        self.prev=x,y
        self.hover=self.ui.button_at(x,y)
        if self.hover and self.hover.startswith('option') and self.picker.cursor is not None:
            self.picker.cursor=int(self.hover[6:])
        if self.hover and self.hover.startswith('preset') and self.task_cursor is not None:
            self.task_cursor=int(self.hover[6:])
        p=self.ui.projection
        over_ball=p and p.x<=x<p.x+p.w and p.y<=y<p.y+p.h and p.hit(self.lab,x,y)
        glfw.set_cursor(self.window,self.hand if self.hover or self.drag or over_ball else None)
        if self.drag:
            self.drag.move(x,y)
        elif self.gesture=='orbit':
            self.ui.cam.azimuth-=dx*.28
            self.ui.cam.elevation=np.clip(self.ui.cam.elevation-dy*.23,-89.,-1.)
        elif self.gesture=='pan':
            p=self.ui.projection
            self.ui.cam.lookat[:]+=(dy*p.up-dx*p.right)*self.ui.cam.distance/p.focal
        self.next_frame=0

    def cancelled(self):
        return self.restart or self.stop or glfw.window_should_close(self.window) or self.external_stop()

    def paint(self):
        glfw.make_context_current(self.window)
        self.ui.draw_live(self)
        glfw.swap_buffers(self.window)
        now=monotonic()
        self.frames+=1
        if now-self.fps_start>=.6:
            self.fps=round(self.frames/(now-self.fps_start))
            self.frames=0
            self.fps_start=now
        self.next_frame=now+(.12 if self.paused or self.locked else .006)

    def service(self,wait=False):
        while True:
            glfw.poll_events()
            if self.cancelled() or STOP_FILE.exists():
                raise Halt('operator_stop')
            if monotonic()>=self.next_frame:
                self.paint()
            if self.paused and self.step:
                if wait:
                    self.step=False
                    self.next_frame=0
                return
            if not self.paused and (not wait or monotonic()>=self.deadline):
                return
            glfw.wait_events_timeout(.012 if self.paused else max(.0001,min(.008,self.deadline-monotonic())))

    def schedule(self):
        self.deadline=max(monotonic()-.08,self.deadline+.02/self.speed)

    def sample(self):
        if self.drives is not None:
            self.drives.sample(self.phase,len(self.answers))

    def tick(self,phase,lab):
        self.clear_force()
        self.phase='Reclose' if self.retry and phase=='Grasp' else phase
        self.sample()
        self.schedule()
        self.service(wait=True)
        self.apply_force()

    def apply_force(self):
        if self.pending:
            color,direction=self.pending
            self.pending=None
            b=self.lab.d.body(BODIES[color])
            b.xfrc_applied[:2]=np.array(direction)*PULSE
            self.manual.append(dict(step=self.lab.sonic.steps,body=color,force_N=b.xfrc_applied[:2].tolist()))
            self.flash_until=monotonic()+1.
            self.next_frame=0
        if self.drag:
            self.drag.apply(self.lab)

    def clear_force(self):
        for body in BODIES.values():
            self.lab.d.body(body).xfrc_applied[:3]=0.

    def inhibit_close(self):
        if not self.suppress:
            return False
        self.suppress=False
        self.manual.append(dict(step=self.lab.sonic.steps,drop=True))
        return True

    def capture_hold(self):
        tcp=self.lab.d.site('left_tcp')
        self.hold=(tcp.xpos.copy(),tcp.xmat.reshape(3,3).copy(),self.lab.grip)

    def background_tick(self):
        self.clear_force()
        self.apply_force()
        self.lab.tick(*self.hold)
        self.sample()
        self.clear_force()
        if self.judge_update:
            self.judge_update()
        self.schedule()

    def wait_model(self):
        self.service()
        for _ in range(4):
            if self.paused:
                if not self.step:
                    break
                self.step=False
                self.next_frame=0
            elif monotonic()<self.deadline:
                break
            self.background_tick()
            self.inference_steps+=1

    def bind_policy(self):
        name=self.picker.selected
        if not available(name):
            raise Halt('model_missing')
        if name!=self.bound_name:
            policy=make_policy(name)
            if isinstance(policy,OfflineVLM):
                policy.wait_hook=self.wait_model
            self.bound_name,self.bound_policy=name,policy
        return self.bound_name,self.bound_policy

    def deciding(self,kind,judge_update):
        self.phase={'target':'Decide','tool':'Tool','replan':'Replan'}[kind]
        if kind=='replan':
            self.replans+=1
            self.history='重拍完成 · 等待模型决策'
        self.judge_update=judge_update
        if kind!='target':
            self.capture_hold()
        self.next_frame=0
        self.service()
        self.deadline=monotonic()

    def decided(self,answer,model):
        self.answer_source=self.bound_name
        self.answers.append((self.phase,answer,model))
        self.calls+=int(model)
        self.decision=answer
        self.service()
        self.deadline=monotonic()

    def target_moved(self,color):
        changes=self.manual[self.planned_at:]
        touched=any(r.get('drag',r.get('body',r.get('release')))==color for r in changes)
        if self.planned_xyz is None or not (touched or (self.drag and self.drag.color==color)):
            return False
        # UI interlock only. Do not supply the measured position to the planner.
        return np.linalg.norm(self.lab.d.body(BODIES[color]).xpos-self.planned_xyz)>=.006

    def target(self,color,side,trial,source):
        self.planned_at=len(self.manual)
        self.planned_xyz=self.lab.d.body(BODIES[color]).xpos.copy()
        self.selection=COLORS[color]+' / '+('左侧' if side=='L' else '右侧')
        self.attempt=trial
        if not self.picked_manually:
            self.push_color=color
        self.retry=source=='local_reclose'
        if source=='replanned':
            self.history=f'重规划 {self.replans} · 重新抓取{COLORS[color]}'
        elif source=='reidentified':
            self.history+=' → 重拍并重新规划'
        elif self.retry:
            self.history+=' → 原地补夹'
        self.next_frame=0
        self.deadline=monotonic()

    def missed(self,cause):
        self.history=CAUSE.get(cause,'抓取失败')
        self.next_frame=0

    def sandbox(self):
        """Keep physics advancing before task dispatch and after completion."""
        self.deadline=monotonic()
        self.next_frame=0
        while not self.restart and not glfw.window_should_close(self.window):
            glfw.poll_events()
            if self.restart or glfw.window_should_close(self.window):
                return
            if self.stop or STOP_FILE.exists() or self.external_stop():
                self.start=False
                self.locked=self.done=self.paused=True
                self.ready=False
                self.status_final=HALTS['operator_stop']
                self.release()
                self.clear_force()
            if self.start and self.ready and not self.paused:
                self.ready=False
                return
            if not self.locked and (self.step or (not self.paused and monotonic()>=self.deadline)):
                self.step=False
                try:
                    self.background_tick()
                except PhysicsError:
                    self.clear_force()
                    self.release()
                    self.ready=False
                    self.paused=self.locked=self.done=self.problem=True
                    self.status_final=HALTS['physics_error']
                    self.next_frame=0
            if monotonic()>=self.next_frame:
                self.paint()
            if self.paused or self.locked:
                glfw.wait_events_timeout(.02)
            else:
                wait=self.deadline-monotonic()
                if wait>0:
                    glfw.wait_events_timeout(min(.006,wait))

    def finish(self,row):
        self.done=True
        self.final_score=row['score']
        self.problem=not row['success']
        self.locked=bool(row['halt']) and row['halt'] not in ('not_supported','detection_failed')
        self.paused=self.locked
        if row['halt']:
            self.status_final=HALTS.get(row['halt'],'已停止')
            if not self.locked:
                self.history='按 R 复位后重新开始'
        elif row['success'] and self.task!='bin':
            self.status_final=COLORS[row['attempts'][-1]['selected']]+'纸团 · '+TASKS[self.task]+'成功'
        elif row['success']:
            self.status_final='、'.join(COLORS[c] for c in row['landed'])+'纸团已入桶'
        else:
            self.status_final='未达到任务要求'
        self.capture_hold()
        self.next_frame=0


def dispatch(s,lab,camera):
    args=s.args
    initial=s.picker.selected
    s.deadline=monotonic()
    s.drives.begin()
    try:
        row=run(lab,camera,None,s.instruction,s.seed,config=Config(primitive=args.primitive),
                table=args.table,fault=s.fault,budget=args.attempts,on_tick=s.tick,
                cancelled=s.cancelled,operator=s,policy_source=s.bind_policy,task=s.task)
    finally:
        s.clear_force()
    used=list(dict.fromkeys(c['strategy'] for c in row['calls']))
    strategy='mixed' if len(used)>1 else (used[0] if used else s.bound_name or initial)
    row.update(strategy=strategy,initial_strategy=initial,selected_strategy=s.picker.selected,
               interventions=s.manual,inference_steps=s.inference_steps,
               replans=s.replans,drives=s.drives.summary())
    out=OUTPUT
    out.mkdir(exist_ok=True)
    s.drives.save(out/'drives.jsonl')
    (out/'last.json').write_text(json.dumps(row,indent=2,allow_nan=False))
    print('Live',strategy,s.task,'success',row['success'],'landed',row['landed'],'halt',row['halt'],
          'sim_s',row['sim_s'],'model_calls',row['model_calls'],flush=True)
    s.finish(row)


def watch(lab,args,cancelled):
    if not glfw.init():
        raise RuntimeError('Live mode requires a desktop display.')
    window=ui=None
    try:
        glfw.window_hint(glfw.RESIZABLE,glfw.TRUE)
        window=glfw.create_window(W,H,'G1-RUA-Bench  |  MuJoCo Studio',None,None)
        if not window:
            raise RuntimeError('Cannot create GLFW window')
        glfw.set_window_size_limits(window,1040,650,glfw.DONT_CARE,glfw.DONT_CARE)
        glfw.make_context_current(window)
        glfw.swap_interval(0)
        ui=Monitor(lab,False)
        s=Session(lab,ui,window,args,cancelled)
        s.start=getattr(args,'autostart',False)
        with mj.Renderer(lab.m,360,640) as camera:
            while not glfw.window_should_close(window):
                lab.reset(s.seed)
                s.drives=DriveMonitor(lab)
                s.sandbox()
                if not s.restart and not glfw.window_should_close(window):
                    dispatch(s,lab,camera)
                    s.sandbox()
                s.reset()
    finally:
        if ui:
            glfw.make_context_current(window)
            ui.close()
        if window:
            glfw.destroy_window(window)
        glfw.terminate()
