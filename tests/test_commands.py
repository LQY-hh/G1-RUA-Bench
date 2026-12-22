"""Verify read-only telemetry and live-only replan guards without a display."""
import numpy as np
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock,patch
import glfw
import mujoco as mj
from control import Lab
from live_rua import Session
from harness import run
from recovery import on_table
from drive_monitor import DriveMonitor, GROUPS


def session():
    s=Session.__new__(Session)
    s.args=SimpleNamespace(instruction='抓红色')
    s.speed=1.
    s.clean=False
    s.external_stop=lambda:False
    s.reset()
    s.service=Mock()
    return s


class Telemetry(TestCase):
    def test_no_editor_and_stop(self):
        s=session()
        s.key(None,glfw.KEY_F2,0,glfw.PRESS,0)
        self.assertFalse(s.paused or s.start or hasattr(s,'editor'))
        s.action_key('start')
        s.key(None,glfw.KEY_F12,0,glfw.PRESS,0)
        self.assertTrue(s.stop and not s.start)

    def test_inspect_while_paused_or_locked(self):
        s=session()
        s.locked=True
        s.preview=True
        s.action_key('group5')
        self.assertEqual(s.group,5)
        self.assertFalse(s.preview or s.start or s.restart)

    def test_decisions_keep_rule_source(self):
        s=session()
        s.phase='Decide'
        s.decided('L',False)
        s.phase='Tool'
        s.decided('P',True)
        self.assertEqual(s.answers,[('Decide','L',False),('Tool','P',True)])
        self.assertEqual(s.calls,1)


class Recovery(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lab=Lab(multi=True)
        cls.renderer=mj.Renderer(cls.lab.m,360,640)

    @classmethod
    def tearDownClass(cls):
        cls.renderer.close()

    def test_drive_order_and_movement_window(self):
        lab=self.lab
        lab.reset(401)
        d=DriveMonitor(lab)
        self.assertEqual([i for _,a,b in GROUPS for i in range(a,b)],list(range(33)))
        self.assertEqual(d.names[15],'left_shoulder_pitch_joint')
        self.assertEqual(d.names[29:],['left_outer','left_inner','right_outer','right_inner'])
        lab.d.qpos[d.index[15]]+=np.radians(.25)
        lab.d.qpos[d.index[29]]+=.0006
        d.sample('Stand',0)
        self.assertEqual(np.where(d.active)[0].tolist(),[15,29])
        for _ in range(5):
            d.sample('Stand',0)
        self.assertFalse(d.active.any())

    def test_report_matches_actuators(self):
        lab=self.lab
        lab.reset(401)
        d=DriveMonitor(lab)
        d.begin()
        lab.tick()
        d.sample('Stand',0)
        saved=lab.d.ctrl.copy()
        r=d.summary()
        self.assertEqual(r['samples'],1)
        np.testing.assert_allclose(r['peak_abs_ctrl'],abs(saved),atol=1e-6)
        np.testing.assert_allclose(r['peak_abs_force'],abs(lab.d.actuator_force),atol=1e-4)
        np.testing.assert_array_equal(lab.d.ctrl,saved)
        np.testing.assert_allclose(saved[29:],[.061,.061,.03,.03])
        d.sample('Stand',0)
        self.assertEqual(len(d.frames),1)

    def execute(self,second):
        self.lab.reset(401)
        s=session()
        s.lab=self.lab
        model=Mock(side_effect=['L',second])
        row=run(self.lab,self.renderer,model,'抓红色',401,fault='slip',operator=s,on_tick=s.tick)
        self.assertEqual(model.call_count,2)
        first,replan=model.call_args_list
        self.assertNotEqual(first.args[0],replan.args[0])
        self.assertIn('滑落',replan.args[1])
        self.assertNotIn('initial_m',replan.args[1])
        self.assertEqual(row['calls'][-1]['kind'],'replan')
        return row

    def test_recovered(self):
        r=self.execute('L')
        self.assertEqual(r['landed'],['red'])
        self.assertEqual(r['attempts'][1]['source'],'replanned')

    def test_wrong_recovery_cannot_switch(self):
        r=self.execute('R')
        self.assertEqual(r['halt'],'identity_conflict')
        self.assertNotIn('Transfer',r['tools'])

    def test_no_support(self):
        self.lab.reset(401)
        self.lab.d.joint('red_free').qpos[2]=1.15
        mj.mj_forward(self.lab.m,self.lab.d)
        self.assertFalse(on_table(self.lab,'red'))

    def test_settle_before_new_observation(self):
        def delayed_support(lab,color):
            return lab.sonic.steps>=self.arrival and on_table(lab,color)
        self.arrival=0
        def dropped(cause):
            if cause=='lost_contact':
                self.arrival=self.lab.sonic.steps+4
        with patch('harness.on_table',side_effect=delayed_support), patch.object(Session,'missed',side_effect=dropped):
            r=self.execute('L')
        self.assertGreaterEqual(r['attempts'][0]['settle_steps'],4)
        self.assertEqual(r['landed'],['red'])
