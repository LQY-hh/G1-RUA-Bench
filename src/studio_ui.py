"""Resizable native MuJoCo workspace. Overlay and operator input share framebuffer coordinates."""
from functools import lru_cache
import glfw
import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from display import Dashboard, NAVY, PANEL, GRAY, TEAL, WHITE
from interaction import Projection, BODIES
from joint_arrows import layout, render_arrows
from drive_monitor import GROUPS, NAMES, MEANING
from model_picker import POLICIES, OPTIONS
from action_tasks import PRESETS, TASKS, COLORS, EXTRA, SKILLS, instruction

AMBER=(1.,.75,.37)
CORAL=(1.,.48,.44)
BLUE=(.52,.78,1.)
EDGE=(.14,.20,.27)
HOVER=(.20,.28,.36)
VIEWS=('ORBIT','head','wrist','bin')
TITLES=('自由视角','头部','左腕','桶内')


@lru_cache(maxsize=12)
def font(size):
    return ImageFont.truetype('.runtime/fonts/NotoSansCJK-Regular.ttc',size,index=2)


@lru_cache(maxsize=600)
def label(text,size,fg,bg,width):
    f=font(size)
    if f.getlength(text)>width:
        while text and f.getlength(text+'…')>width:
            text=text[:-1]
        text+='…'
    rgb=lambda c:tuple(round(255*x) for x in c)
    img=Image.new('RGB',(4*(int(f.getlength(text))//4+1),size+10),rgb(bg))
    ImageDraw.Draw(img).text((1,size+2),text,font=f,fill=rgb(fg),anchor='ls')
    return np.ascontiguousarray(np.asarray(img)[::-1])


class Monitor(Dashboard):
    def __init__(self,lab,offscreen):
        super().__init__(lab,offscreen)
        self.buttons={}
        self.projection=None
        self.w,self.h=1280,720

    def pixels(self):
        buf=np.empty((self.h,self.w,3),dtype=np.uint8)
        mj.mjr_readPixels(buf,None,mj.MjrRect(0,0,self.w,self.h),self.ctx)
        return buf[::-1].copy()

    def write(self,x,y,text,size=15,fg=WHITE,bg=NAVY,width=500,center=False):
        buf=label(text,size,fg,bg,width)
        h,w=buf.shape[:2]
        if center:
            x-=w//2
            y-=h//2
        mj.mjr_drawPixels(buf.ravel(),None,mj.MjrRect(int(x),int(self.h-y-h),w,h),self.ctx)

    def rect(self,x,y,w,h,c):
        self.box(x,self.h-y-h,w,h,c)

    def button_at(self,x,y):
        return next((k for k,(a,b,w,h) in self.buttons.items() if a<=x<a+w and b<=y<b+h),None)

    def button(self,key,text,x,y,w,h=34,style=None,enabled=True):
        bg,fg=EDGE,WHITE
        if style=='active':
            bg,fg=(.09,.26,.28),TEAL
        if style=='primary':
            bg,fg=TEAL,NAVY
        if style=='stop':
            bg,fg=(.32,.15,.16),CORAL
        if enabled:
            self.buttons[key]=(x,y,w,h)
            if key==self.hover:
                bg=HOVER if style!='primary' else (.43,.98,.85)
        else:
            bg,fg=PANEL,(.38,.47,.54)
        self.rect(x,y,w,h,bg)
        self.write(x+w//2,y+h//2,text,15,fg,bg,w-8,True)

    def main_view(self,s,rect):
        x,y,w,h=rect
        camera=self.cam
        if self.active:
            camera=mj.MjvCamera()
            camera.type=mj.mjtCamera.mjCAMERA_FIXED
            camera.fixedcamid=self.lab.m.camera(VIEWS[self.active]).id
        mj.mjv_updateScene(self.lab.m,self.lab.d,self.opt,None,camera,mj.mjtCatBit.mjCAT_ALL,self.scene)
        self.projection=Projection(self.scene,rect)
        self.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=True
        if s.drag:
            s.drag.draw(self.lab,self.scene)
        mj.mjr_render(mj.MjrRect(x,self.h-y-h,w,h),self.scene,self.ctx)

    def mark_joints(self,s):
        if s.markers and not self.active and not s.preview:
            _,a,b=GROUPS[s.group]
            if self.hover and self.hover.startswith('axis') and self.hover in self.buttons:
                a=int(self.hover[4:])
                b=a+1
            render_arrows(list(layout(self.projection,self.lab,s.drives,a,b)),self.h)

    def decisions(self,s,edge):
        self.rect(14,54,edge-28,56,PANEL)
        self.write(24,60,'最近输出',14,GRAY,PANEL)
        result='等待选物'
        if s.answers:
            phase,code,model=s.answers[-1]
            action='重抓' if phase=='Replan' and code in ('L','R') else ''
            source=POLICIES[s.answer_source][0].split()[0] if model else '规则'
            if not model and s.answer_source=='rgb' and phase!='Tool':
                source='RGB'
            if model and s.answer_source=='hybrid':
                source='Qwen3-VL'
            meaning=MEANING.get(code)
            if s.task!='bin' and phase=='Tool' and code!='S':
                if s.args.primitive=='skill' and code==SKILLS[s.task][0]:
                    meaning=TASKS[s.task]
                else:
                    meaning=next((v for k,v in EXTRA.values() if k==code),meaning)
            result=source+'   '+code+'   '+action+(meaning or '未知动作')
        self.write(112,58,result,15,TEAL,PANEL,edge//2-120)
        self.write(24,84,'决策序列',13,GRAY,PANEL)
        chain='  →  '.join(code+('' if model else ' (无模型)') for _,code,model in s.answers[-8:])
        self.write(112,84,chain or '尚无输出',13,WHITE,PANEL,edge//2-125)
        mid=edge//2+12
        self.rect(mid-16,64,1,36,EDGE)
        self.write(mid,60,'执行阶段',14,GRAY,PANEL)
        self.write(mid+84,58,s.action+'    '+s.selection,16,WHITE,PANEL,edge-mid-103)
        mode='左臂 IK / PD 7    SONIC 22' if self.lab.arm_ik else 'SONIC 29'
        self.write(mid,84,'模型直驱 0    '+mode+'    手指 4',13,BLUE,PANEL,edge-mid-18)

    def joints(self,s,edge,h):
        d=s.drives
        width=(edge-24)//6
        strength=np.minimum(1,np.abs(self.lab.d.ctrl)/self.lab.m.actuator_ctrlrange[:,1])
        for g,(title,a,b) in enumerate(GROUPS):
            x=14+g*width
            key='group'+str(g)
            selected=g==s.group and not s.preview
            bg=HOVER if self.hover==key else (.09,.26,.28) if selected else PANEL
            self.buttons[key]=(x,h-142,width-6,60)
            self.rect(x,h-142,width-6,60,bg)
            self.write(x+9,h-139,title,15,TEAL if selected else WHITE,bg)
            self.write(x+width-58,h-137,f'{sum(d.active[a:b])} / {b-a}',13,GRAY,bg)
            step=(width-21)/(b-a)
            for i in range(a,b):
                left=x+8+int((i-a)*step)
                w=int(step)-2
                self.rect(left,h-113,w,9,EDGE)
                size=round(strength[i]*w)
                if size:
                    self.rect(left,h-113,size,9,BLUE)
                self.rect(left,h-100,w,9,TEAL if d.active[i] else EDGE)
        self.write(15,h-80,'蓝  驱动给定 / 上限',13,BLUE)
        self.write(156,h-80,'绿  近 100 ms 变化 ≥ 0.2° 或 0.5 mm',13,TEAL)
        self.write(427,h-80,'点击部位查看各关节    ·    运动中  %d / 33'%sum(d.active),13,WHITE,width=edge-435)

    def detail(self,s,x,h):
        group,a,b=GROUPS[s.group]
        fingers=a==29
        source='位置伺服' if fingers else 'IK / PD' if self.lab.arm_ik and a==15 else 'SONIC'
        self.write(x,386,'相机预览' if s.preview else group+'   /   '+source,16,WHITE,PANEL,162)
        self.button('detail','关节驱动' if s.preview else '相机预览',x+174,382,106,30)
        if s.preview:
            self.preview=3 if self.lab.released else 1
            if self.preview==self.active:
                self.preview=2
            self.write(x,424,TITLES[self.preview]+'相机    /    点击放大',14,GRAY,PANEL)
            self.buttons['cam_preview']=(x,453,280,156)
            self.draw_view(VIEWS[self.preview],(x,h-609,280,156),False)
            return
        d=s.drives
        units='实测、变化、给定 mm    输出 N' if fingers else '实测、变化 °    给定、输出 N·m'
        self.write(x,417,units,13,GRAY,PANEL,280)
        for col,title in enumerate(('关节','实测','变化','给定','输出')):
            self.write(x+25+col*57,452,title,13,GRAY,PANEL,54,True)
        dy=min(27,(h-522)//6)
        for i in range(a,b):
            y=476+(i-a)*dy
            key='axis'+str(i)
            self.buttons[key]=(x,y-dy//2,280,dy)
            bg=HOVER if self.hover==key else PANEL
            if bg==HOVER:
                self.rect(x,y-dy//2,280,dy,bg)
            ctrl=self.lab.d.ctrl[i]*(1000 if fingers else 1)
            actual=self.lab.d.actuator_force[i]
            fg=TEAL if d.active[i] else WHITE
            values=(NAMES[i],f'{d.q[i]:.1f}',f'{d.delta[i]:+.1f}',f'{ctrl:.2f}',f'{actual:.2f}')
            for col,value in enumerate(values):
                color=(fg,WHITE,fg,BLUE,AMBER)[col]
                self.write(x+25+col*57,y,value,13,color,bg,55,True)
        if fingers:
            self.write(x,482+4*dy,f'左夹爪开度   {sum(d.q[29:31]):.1f} mm',15,TEAL,PANEL)
        hint='绿色为运动方向   灰色为正向   悬停单看' if s.markers and not self.active else '给定为控制输入    输出为执行器实际出力'
        self.write(x,h-32,hint,13,GRAY,PANEL,280)

    def model_menu(self,s,edge):
        picker=s.picker
        if picker.cursor is None:
            return
        x=edge-342
        y=126
        self.rect(x-2,y-2,334,406,EDGE)
        self.rect(x,y,330,402,NAVY)
        self.write(x+14,y+9,'本地多模态模型',16,WHITE)
        self.write(x+218,y+11,'离线  /  CPU',13,TEAL)
        y+=40
        for i,name in enumerate(OPTIONS):
            if i in (3,6):
                self.write(x+14,y+1,'辅助策略' if i==3 else '对照组  /  无模型',13,GRAY)
                y+=25
            enabled=picker.enabled[name]
            label,cls=POLICIES[name]
            key='option'+str(i)
            if enabled:
                self.buttons[key]=(x+10,y,310,32)
            bg=HOVER if i==picker.cursor else PANEL
            self.rect(x+10,y,310,32,bg)
            color=TEAL if picker.selected==name else WHITE
            self.write(x+20,y+4,label,15,color if enabled else GRAY,bg,181)
            tag='已选' if picker.selected==name else ('Q4_K_M' if name=='qwen' else 'Q8_0' if i<3 else name)
            self.write(x+208,y+5,tag if enabled else '文件缺失',13,TEAL if tag=='已选' else GRAY,bg,107)
            y+=35
        self.write(x+14,y+4,'下一次决策生效    Enter 选择    Esc 收起',13,GRAY,NAVY,305)

    def task_menu(self,s,edge):
        if s.task_cursor is None:
            return
        x,y=edge-342,126
        self.rect(x-2,y-2,334,372,EDGE)
        self.rect(x,y,330,368,NAVY)
        self.write(x+15,y+10,'动作任务',16,WHITE)
        self.write(x+145,y+12,'上下键选择    Enter 确认',13,GRAY)
        y+=44
        for i,(task,color) in enumerate(PRESETS):
            key='preset'+str(i)
            self.buttons[key]=(x+10,y,310,32)
            bg=HOVER if i==s.task_cursor else PANEL
            self.rect(x+10,y,310,32,bg)
            self.write(x+23,y+4,COLORS[color]+'纸团',14,CORAL if color=='red' else WHITE,bg)
            self.write(x+127,y+4,TASKS[task],15,WHITE,bg)
            if s.task==task and s.instruction==instruction(task,color):
                self.write(x+263,y+5,'已选',13,TEAL,bg)
            y+=36
        tip='切换后复位当前布局，按 Enter 开始' if s.done else '保留当前场景，选好后按 Enter 开始'
        self.write(x+14,y+3,tip,13,GRAY,NAVY,305)

    def draw_live(self,s):
        self.w,self.h=glfw.get_framebuffer_size(s.window)
        w,h=self.w,self.h
        if w<400 or h<300:
            return
        self.buttons={}
        self.hover=s.hover
        if s.clean:
            self.main_view(s,(0,0,w,h))
            return
        pad=16
        edge=w-312
        x=edge+pad
        self.rect(0,0,w,h,NAVY)
        self.rect(edge,0,312,h,PANEL)
        self.decisions(s,edge)
        self.rect(16,17,4,24,TEAL)
        self.write(30,13,'G1   /   MuJoCo',19,TEAL)
        for i,title in enumerate(TITLES):
            self.button('cam'+str(i),title,203+85*i,12,80,32,'active' if self.active==i else None)
        self.button('home','回正',544,12,62,32)
        self.button('clean','隐藏  V',612,12,82,32)
        if edge>808:
            self.button('markers','关节箭头 J',700,12,96,32,'active' if s.markers else None)
        if edge>954:
            self.write(edge-154,16,f'{self.lab.d.time:07.2f} s    {s.fps:02d} fps',14,GRAY)

        # All sizes here are in framebuffer pixels; the dock stays usable on a smaller screen.
        self.write(x,12,'仿真控制',20,WHITE,PANEL)
        self.write(x+176,16,f'种子  {s.seed}',14,GRAY,PANEL,width=105)
        self.button('pause','继续' if s.paused else '暂停',x,54,90,enabled=not s.locked)
        self.button('step','单步',x+95,54,85,enabled=not s.locked)
        self.button('reset','重置  R',x+185,54,95)
        for i,rate in enumerate((.25,.5,1.)):
            self.button('rate'+str(i),f'{rate:g} ×',x+95*i,95,90,30,
                        'active' if rate==s.speed else None)
        self.rect(x,140,280,1,EDGE)
        selected=s.picker.selected
        pending=s.bound_name and s.bound_name!=selected
        prefix='下次' if pending else ('对照' if POLICIES[selected][1] is None else '端侧')
        self.button('models',prefix+'   '+POLICIES[selected][0]+'     切换 M',x,148,280,31,'active')
        if s.ready or s.done:
            label=s.instruction.replace('\n',' ')
            if s.task=='shift':
                label='桌面移位 · '+('红色' if '红' in label else '白色')+'纸团'
            self.button('tasks','任务 T     '+label,x,182,280,27)
        else:
            self.write(x,183,s.args.primitive.upper()+'   '+s.instruction.replace('\n',' ')[:70],14,WHITE,PANEL,274)
        self.button('fault','故障  ·  '+s.mode,x,212,173,34,'active' if s.fault!='none' else None,s.ready)
        self.button('new','换布局',x+180,212,100)
        if s.ready:
            self.button('start','开始任务     Enter',x,255,280,40,'primary')
        elif s.done:
            self.button('reset_done','复位到自由场景',x,255,280,40,'primary')
        else:
            self.button('stop','停止任务     F12',x,255,280,40,'stop')
        self.write(x,300,s.status,17,AMBER if s.paused or s.problem else TEAL,PANEL,276)
        self.write(x,326,f'模型 {s.calls} 次    重规划 {s.replans} 次    接触 {sum(self.lab.contacts)}/2',14,WHITE,PANEL,276)
        score=s.final_score if s.final_score is not None else self.lab.score
        self.write(x,349,s.history if s.history!='无' and not s.done else f'任务进度 {score}/100',
                   14,AMBER if s.history!='无' and not s.done else GRAY,PANEL,276)
        self.rect(x,376,280,1,EDGE)
        self.detail(s,x,h)
        self.main_view(s,(0,118,edge,h-268))
        self.mark_joints(s)
        self.rect(0,h-150,edge,150,NAVY)
        self.joints(s,edge,h)
        self.write(16,h-56,s.disturbance,15,TEAL,width=363)
        b=self.lab.d.body(BODIES[s.push_color])
        pos='   '.join(f'{a:+.3f}' for a in b.xpos)
        self.write(366,h-56,f'XYZ  {pos} m     步数 {self.lab.sonic.steps}',14,GRAY,width=edge-374)
        self.write(16,h-29,'拖纸团  施力     Shift+拖  提起     拖空白  旋转     右拖  平移     滚轮  缩放     空格  暂停     J  关节箭头     V  面板',13,WHITE,width=edge-28)
        self.model_menu(s,edge)
        self.task_menu(s,edge)
