"""Hybrid task control. The free pelvis is never actuated or reset during a trial."""
import mujoco as mj
import numpy as np
from scipy.spatial.transform import Rotation
from scene import build,reset,BALL,BIN,R,INNER
from sonic import Sonic,HOME,KP,KD

ARM = slice(15,22)
P_GAIN = np.array([115,115,75,85,32,31,31])
D_GAIN = np.array([9,9,4,5,1.2,1.1,1.1])


class PhysicsError(RuntimeError):
    """The current episode must not take another step before reset."""


class Lab:
    def __init__(self, multi=False):
        self.multi = multi
        self.m = build(multi)
        self.d = mj.MjData(self.m)
        self.scratch = mj.MjData(self.m)
        self.sonic = Sonic()
        j = self.m.actuator_trnid[:29,0]
        self.iq = self.m.jnt_qposadr[j]
        self.iv = self.m.jnt_dofadr[j]
        self.limits = self.m.jnt_range[j[ARM]].T
        self.reset()

    def reset(self, seed=None):
        reset(self.m,self.d,seed)
        self.sonic.reset()
        self.qarm = HOME[ARM].copy()
        self.score = 0
        self.released = False
        self.streak = 0
        self.min_z = self.d.qpos[2]
        self.grip = .061
        self.arm_ik = False
        self.faulted = False
        self.reference = HOME.copy()
        self.contacts = [False,False]

    def ik(self, xyz, mat):
        m,d = self.m,self.scratch
        d.qpos[:] = self.d.qpos
        d.qpos[self.iq[ARM]] = self.qarm
        jac = np.empty((6,m.nv))
        for _ in range(12):
            mj.mj_kinematics(m,d)
            mj.mj_comPos(m,d)
            mj.mj_camlight(m,d)
            w = d.body('left_wrist_yaw_link')
            rot = w.xmat.reshape(3,3)
            e = np.r_[xyz-w.xpos-rot[:,0]*.155,
                      .105*Rotation.from_matrix(mat@rot.T).as_rotvec()]
            if np.linalg.norm(e)<.00025:
                break
            mj.mj_jac(m,d,jac[:3],jac[3:],w.xpos+rot[:,0]*.155,w.id)
            j = jac[:,self.iv[ARM]]
            j[3:] *= .105
            dq = j.T @ np.linalg.solve(j@j.T+.00035*np.eye(6),e)
            d.qpos[self.iq[ARM]] = np.clip(d.qpos[self.iq[ARM]] + np.clip(dq,-.1,.1), *self.limits)
        return d.qpos[self.iq[ARM]]

    def check_state(self):
        d=self.d
        if (self.faulted or d.qpos[2]<.52 or not np.isfinite(d.time)
                or not np.isfinite(d.qpos).all() or not np.isfinite(d.qvel).all()):
            self.faulted=True
            raise PhysicsError('Fall or invalid physical state')

    def tick(self, target=None, rotation=None, grip=.061):
        m,d = self.m,self.d
        self.check_state()
        start_time=d.time
        self.arm_ik = target is not None
        ref = HOME.copy()
        if target is not None:
            goal = self.ik(target,rotation)
            self.qarm += np.clip(goal-self.qarm,-.055,.055)
            ref[ARM] = self.qarm
        out = self.sonic.predict(d.body('pelvis').xmat.reshape(3,3), d.qvel[3:6],
                                 d.qpos[self.iq],d.qvel[self.iv],np.tile(ref,(10,1)))
        self.reference[:] = out
        if self.arm_ik:
            self.reference[ARM] = self.qarm
        self.grip = grip
        d.ctrl[29:] = [grip,grip,.03,.03]
        for _ in range(10):
            q,dq = d.qpos[self.iq], d.qvel[self.iv]
            torque = KP*(out-q)-KD*dq
            if target is not None:
                torque[ARM] = P_GAIN*(self.qarm-q[ARM])-D_GAIN*dq[ARM]+d.qfrc_bias[self.iv[ARM]]
            d.ctrl[:29] = torque
            mj.mj_step(m,d)
        mj.mj_forward(m,d)
        if target is None:
            self.qarm = d.qpos[self.iq[ARM]].copy()
        self.min_z = min(self.min_z,d.qpos[2])
        # MuJoCo may automatically reset a divergent integration step.
        if d.time<start_time+9.5*m.opt.timestep:
            self.faulted=True
        self.check_state()
        if not self.multi:
            self.evaluate()

    def evaluate(self):
        m,d = self.m,self.d
        p = d.body('paper').xpos
        ball = m.geom('ball').id
        touching = {int(g) for c in d.contact if ball in c.geom for g in c.geom}
        self.contacts = [m.geom('left_'+s).id in touching for s in ('outer','inner')]
        over = np.linalg.norm(p[:2]-BIN[:2]) < INNER-R
        if self.score==0 and any(self.contacts):
            self.score=25
        if self.score==25 and all(self.contacts) and p[2]>BALL[2]+.045:
            self.score=50
        if self.score==50 and all(self.contacts) and over and p[2]>BIN[2]+R:
            self.score=75
        if self.score>=75:
            if over and not any(self.contacts) and self.grip>.05 and p[2]>BIN[2]:
                self.released=True
            stable = self.released and over and p[2]<BIN[2]-R and m.geom('bin_bottom').id in touching
            self.streak = self.streak+1 if stable else 0
            self.score=100 if self.streak>=20 else 75
