"""Project the current viewport and couple a mouse handle to a physical paper ball."""
import numpy as np
import mujoco as mj
from scene import R

BODIES={'red':'red','white':'paper'}


class Projection:
    def __init__(self,scene,rect):
        self.x,self.y,self.w,self.h=rect
        cam=mj.mjv_averageCamera(*scene.camera)
        self.eye=cam.pos.astype(float)
        self.front=cam.forward.astype(float)
        self.up=cam.up.astype(float)
        self.right=np.cross(self.front,self.up)
        self.focal=self.h*cam.frustum_near/(cam.frustum_top-cam.frustum_bottom)
        self.center=np.array([self.x+self.w/2,self.y+self.h/2])

    def project(self,point):
        diff=point-self.eye
        depth=np.dot(diff,self.front)
        if depth<=0:
            return None,0
        scale=self.focal/depth
        return self.center+scale*np.array([diff@self.right,-diff@self.up]),scale

    def hit(self,lab,x,y):
        hits=[]
        for color,name in BODIES.items():
            p=lab.d.body(name).xpos
            uv,k=self.project(p)
            if uv is not None and np.linalg.norm(uv-[x,y])<=max(10,R*k+3):
                hits.append((-k,color))
        return min(hits)[1] if hits else None

    def plane(self,x,y,anchor,vertical=False):
        dx,dy=(np.array([x,y])-self.center)/self.focal
        ray=self.front+dx*self.right-dy*self.up
        normal=self.front if vertical else np.array([0.,0.,1.])
        slope=ray@normal
        if abs(slope)<.03:
            return anchor.copy()
        t=((anchor-self.eye)@normal)/slope
        return self.eye+t*ray if t>0 else anchor.copy()


class Handle:
    """Damped spring, applied as external force. Never edits position or velocity."""
    def __init__(self,lab,color,projection,x,y,vertical=False):
        self.color=color
        self.name=BODIES[color]
        self.projection=projection
        self.vertical=vertical
        self.anchor=lab.d.body(self.name).xpos.copy()
        self.target=self.anchor.copy()
        self.offset=self.anchor-projection.plane(x,y,self.anchor,vertical)

    def move(self,x,y):
        goal=self.projection.plane(x,y,self.anchor,self.vertical)+self.offset
        self.target=np.clip(goal,[-.3,-.6,.04],[1.,.9,1.45])

    def apply(self,lab):
        b=lab.d.body(self.name)
        v=lab.d.joint(self.name+'_free').qvel[:3]
        force=12.*(self.target-b.xpos)-1.06*v
        if self.vertical:
            force[2]+=lab.m.body(self.name).mass[0]*9.81
        else:
            force[2]=0.
        cap=.62 if self.vertical else .25
        force*=min(1.,cap/max(1e-6,np.linalg.norm(force)))
        b.xfrc_applied[:3]+=force

    def draw(self,lab,scene):
        if scene.ngeom+2>scene.maxgeom:
            return
        for line in (False,True):
            g=scene.geoms[scene.ngeom]
            mj.mjv_initGeom(g,mj.mjtGeom.mjGEOM_SPHERE,np.array([.009]*3),self.target,
                            np.eye(3).ravel(),np.array([.32,1.,.8,.95],np.float32))
            if line:
                mj.mjv_connector(g,mj.mjtGeom.mjGEOM_LINE,3.,lab.d.body(self.name).xpos,self.target)
            scene.ngeom+=1
