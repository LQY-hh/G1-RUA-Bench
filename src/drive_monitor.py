"""Read-only telemetry from the last MuJoCo substep of each SONIC cycle."""
from collections import deque
import json
import numpy as np

GROUPS=(('左腿',0,6),('右腿',6,12),('腰部',12,15),('左臂',15,22),('右臂',22,29),('夹爪',29,33))
LEG=('髋俯仰','髋侧摆','髋旋转','膝屈伸','踝俯仰','踝侧摆')
ARM=('肩俯仰','肩侧摆','肩旋转','肘屈伸','腕滚转','腕俯仰','腕旋转')
NAMES=LEG*2+('腰旋转','腰侧摆','腰俯仰')+ARM*2+('左外指','左内指','右外指','右内指')
MEANING={'L':'选头部相机左侧','R':'选头部相机右侧','P':'移至桶口并释放','S':'停止',
         'A':'对齐','G':'闭爪','U':'提起','T':'移至桶口','O':'松开'}
SCALE=np.array([180/np.pi]*29+[1000.]*4)
THRESHOLD=np.array([.2]*29+[.5]*4)


class DriveMonitor:
    def __init__(self,lab):
        self.lab=lab
        ids=lab.m.actuator_trnid[:,0]
        self.names=[lab.m.joint(i).name for i in ids]
        self.index=lab.m.jnt_qposadr[ids]
        self.q=lab.d.qpos[self.index]*SCALE
        self.window=deque([self.q],maxlen=6)
        self.delta=np.zeros_like(self.q)
        self.active=np.zeros(33,dtype=bool)
        self.frames=[]
        self.recording=False

    def begin(self):
        self.frames.clear()
        self.recording=True

    def sample(self,phase,decision):
        lab=self.lab
        self.q=lab.d.qpos[self.index]*SCALE
        self.window.append(self.q)
        self.delta=self.q-self.window[0]
        self.active=np.abs(self.delta)>=THRESHOLD
        if self.recording:
            self.frames.append((lab.sonic.steps,phase,decision,lab.arm_ik,self.q,
                                lab.reference.copy(),lab.d.ctrl.copy(),lab.d.actuator_force.copy()))

    def summary(self):
        self.recording=False
        info=dict(joints=self.names,samples=len(self.frames),sample_hz=50,
                  units=dict(q='deg[29], mm[4]',reference='rad[29]',ctrl='Nm[29], m[4]',force='Nm[29], N[4]'))
        if self.frames:
            q,_,ctrl,force=(np.stack(a) for a in list(zip(*self.frames))[4:])
            info.update(range_q=np.ptp(q,axis=0).round(4).tolist(),
                        peak_abs_ctrl=np.abs(ctrl).max(axis=0).round(6).tolist(),
                        peak_abs_force=np.abs(force).max(axis=0).round(4).tolist())
        return info

    def save(self,path):
        with path.open('w') as out:
            for step,phase,decision,ik,q,ref,ctrl,force in self.frames:
                row=dict(step=step,phase=phase,last_call=decision,left_ik=ik,
                         q=q.round(5).tolist(),reference=ref.round(7).tolist(),
                         ctrl=ctrl.round(7).tolist(),force=force.round(6).tolist())
                out.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
        self.frames.clear()
