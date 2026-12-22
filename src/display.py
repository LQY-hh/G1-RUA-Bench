"""Native MuJoCo multi-camera dashboard for an interactive window or EGL output."""
import numpy as np
import mujoco as mj

W,H = 1280,720
NAVY=(.046,.076,.112)
PANEL=(.085,.129,.18)
TEAL=(.24,.88,.76)
WHITE=(.93,.96,.99)
GRAY=(.62,.71,.78)


class Dashboard:
    def __init__(self,lab,offscreen):
        self.lab=lab
        self.ctx=mj.MjrContext(lab.m,150)
        self.scene=mj.MjvScene(lab.m,maxgeom=600)
        self.opt=mj.MjvOption()
        self.home()
        self.active=0
        self.rgb=False
        mj.mjr_setBuffer(int(offscreen),self.ctx)

    def home(self):
        self.cam=mj.MjvCamera()
        self.cam.lookat[:]=[.12,.18,.695]
        self.cam.distance=2.14
        self.cam.azimuth=166
        self.cam.elevation=-27

    def box(self,x,y,w,h,col):
        mj.mjr_rectangle(mj.MjrRect(x,y,w,h),*col,1.)

    def text(self,x,y,s,col=WHITE):
        mj.mjr_rectangle(mj.MjrRect(0,0,W,H),0,0,0,0)
        mj.mjr_text(0,s,self.ctx,x/W,y/H,*col)

    def draw_view(self,view,rect,shadow):
        cam=self.cam
        if isinstance(view,str):
            cam=mj.MjvCamera()
            cam.type=mj.mjtCamera.mjCAMERA_FIXED
            cam.fixedcamid=self.lab.m.camera(view).id
        mj.mjv_updateScene(self.lab.m,self.lab.d,self.opt,None,cam,mj.mjtCatBit.mjCAT_ALL,self.scene)
        self.scene.flags[mj.mjtRndFlag.mjRND_SHADOW]=shadow
        mj.mjr_render(mj.MjrRect(*rect),self.scene,self.ctx)

    def estimate(self):
        from perception import calibrate, locate
        rect = (0, 0, 640, 360)
        self.draw_view('head', rect, True)
        buf = np.empty((360,640,3), dtype=np.uint8)
        mj.mjr_readPixels(buf, None, mj.MjrRect(*rect), self.ctx)
        xyz, _, _ = locate(buf[::-1], calibrate(self.lab))
        return xyz

    def draw(self,phase,paused=False):
        lab=self.lab
        self.box(0,0,W,H,NAVY)
        views=['ORBIT','bin' if lab.released else 'head','wrist']
        views[0],views[self.active]=views[self.active],views[0]
        for i,(view,rect) in enumerate(zip(views,[(16,66,866,594),(898,445,366,215),(898,183,366,215)])):
            self.draw_view(None if view=='ORBIT' else view,rect,i==0)
        self.box(16,679,5,23,TEAL)
        self.text(32,682,'G1  /  SONIC BENCH')
        self.text(260,682,getattr(self,'task_name','RGB   PAPER TO BIN' if self.rgb else '01    PAPER TO BIN'),GRAY)
        self.text(574,682,'PAUSED' if paused else phase.upper(),TEAL)
        self.text(778,682,f'{lab.d.time:05.2f} s')
        self.text(898,682,'CAM  01     '+views[1].upper(),GRAY)
        self.text(898,414,'CAM  02     '+views[2].upper(),GRAY)
        self.box(898,66,366,105,PANEL)
        self.text(914,140,'PELVIS',GRAY)
        self.text(1082,140,'FINGERS',GRAY)
        self.text(914,111,f'{lab.d.qpos[2]:.3f} m')
        self.text(1082,111,'CONTACT' if all(lab.contacts) else 'OPEN',TEAL if all(lab.contacts) else WHITE)
        self.text(914,79,'SONIC  50 Hz    SIM  500 Hz',GRAY)
        for i,s in enumerate(['CONTACT','LIFT','OVER BIN','SETTLED']):
            reached=lab.score >= 25*(i+1)
            x=16+i*222
            self.box(x,47,204,4,TEAL if reached else PANEL)
            self.text(x,16,s,TEAL if reached else GRAY)
        self.text(898,22,'GRASP PROGRESS' if lab.multi else 'TASK PROGRESS',GRAY)
        self.text(1147,22,f'{lab.score:3d} / 100',TEAL)

    def pixels(self):
        buf=np.empty((H,W,3),dtype=np.uint8)
        mj.mjr_readPixels(buf,None,mj.MjrRect(0,0,W,H),self.ctx)
        return buf[::-1].copy()

    def close(self):
        self.ctx.free()


def live(lab,seed=None,policy='fixed'):
    rgb=policy!='fixed'
    import glfw
    import time
    from task import baseline
    if not glfw.init():
        raise RuntimeError('GLFW requires a desktop display. Use ./run video in headless sessions.')
    glfw.window_hint(glfw.RESIZABLE,glfw.FALSE)
    window=glfw.create_window(W,H,'G1-RUA-Bench   |   Space pause   R reset   Tab camera   H home   Esc quit',None,None)
    if not window:
        glfw.terminate()
        raise RuntimeError('Cannot create OpenGL window')
    glfw.make_context_current(window)
    ui=Dashboard(lab,False)
    ui.rgb=rgb
    paused=False
    phase='Stand'
    stream=baseline(lab,select=ui.estimate if rgb else None,inward=policy=='rgb-inward')
    def key(win,k,scan,act,mods):
        nonlocal paused,stream,phase
        if act!=glfw.PRESS:
            return
        if k==glfw.KEY_ESCAPE:
            glfw.set_window_should_close(win,True)
        elif k==glfw.KEY_SPACE:
            paused=not paused
        elif k==glfw.KEY_R:
            lab.reset(seed)
            stream=baseline(lab,select=ui.estimate if rgb else None,inward=policy=='rgb-inward')
            paused=False
            phase='Stand'
        elif k==glfw.KEY_TAB:
            ui.active=(ui.active+1)%3
        elif k==glfw.KEY_H:
            ui.home()
            ui.active=0
    def scroll(win,dx,dy):
        ui.cam.distance=np.clip(ui.cam.distance*np.exp(-dy*.10),.35,5.)
    prev=glfw.get_cursor_pos(window)
    def cursor(win,x,y):
        nonlocal prev
        if glfw.get_mouse_button(win,glfw.MOUSE_BUTTON_LEFT):
            ui.cam.azimuth-=(x-prev[0])*.28
            ui.cam.elevation=np.clip(ui.cam.elevation-(y-prev[1])*.23,-89.,-3.)
        if glfw.get_mouse_button(win,glfw.MOUSE_BUTTON_RIGHT):
            ui.cam.lookat[2]+=(y-prev[1])*.0016
        prev=(x,y)
    glfw.set_cursor_pos_callback(window,cursor)
    glfw.set_key_callback(window,key)
    glfw.set_scroll_callback(window,scroll)
    try:
        tick=time.monotonic()
        while not glfw.window_should_close(window):
            glfw.poll_events()
            now=time.monotonic()
            if paused:
                tick=now
            for _ in range(8):
                if paused or now<tick:
                    break
                try:
                    phase,_=next(stream)
                except StopIteration:
                    paused=True
                tick+=.02
            ui.draw(phase,paused)
            glfw.swap_buffers(window)
            time.sleep(.01)
    finally:
        ui.close()
        glfw.destroy_window(window)
        glfw.terminate()
