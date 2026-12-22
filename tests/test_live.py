"""Headless checks for operator input and physical interactions."""
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
import numpy as np
from live_rua import Session, glfw, PULSE
from rua_policy import Qwen
from harness import Halt


class Live(TestCase):
    def setUp(self):
        s=self.session=Session.__new__(Session)
        s.speed=1.
        s.seed=401
        s.fault="none"
        s.reset(True)
        s.ui=SimpleNamespace(active=0)
        self.forces={n:SimpleNamespace(xfrc_applied=np.zeros(6)) for n in ('red','paper')}
        s.lab=SimpleNamespace(d=SimpleNamespace(body=self.forces.get),sonic=SimpleNamespace(steps=50))
        s.service=Mock()

    def press(self,k):
        self.session.key(None,k,0,glfw.PRESS,0)

    def test_pulse_applies_to_selected_object_for_one_tick(self):
        s=self.session
        self.press(glfw.KEY_C)
        self.press(glfw.KEY_UP)
        self.assertTrue(s.paused)
        self.assertFalse(self.forces['paper'].xfrc_applied.any())
        self.press(glfw.KEY_SPACE)
        s.tick('Stand',s.lab)
        self.assertEqual(self.forces['paper'].xfrc_applied[0],PULSE)
        self.assertFalse(self.forces['red'].xfrc_applied.any())
        s.tick('Stand',s.lab)
        self.assertFalse(self.forces['paper'].xfrc_applied.any())
        self.assertEqual(len(s.manual),1)

    def test_commands_and_camera(self):
        s=self.session
        for expected in (1,2,3,0):
            self.press(glfw.KEY_TAB)
            self.assertEqual(s.ui.active,expected)
        self.press(glfw.KEY_F)
        self.assertTrue(s.inhibit_close())
        self.assertFalse(s.inhibit_close())
        self.press(glfw.KEY_X)
        self.assertTrue(s.cancelled())
        self.press(glfw.KEY_R)
        self.assertTrue(s.restart)
        s.reset()
        self.assertFalse(s.stop or s.restart or s.manual or s.suppress)

    def test_cancel_decoder(self):
        model=Qwen()
        model.wait_hook=Mock(side_effect=Halt('operator_stop'))
        with patch('rua_policy.subprocess.Popen') as launch:
            child=launch.return_value.__enter__.return_value
            child.poll.return_value=None
            with self.assertRaises(Halt):
                model._decode(['fake'],{})
            child.kill.assert_called_once()
            child.communicate.assert_called_once()

    def test_free_scene_start_pause_and_fault_selection(self):
        s=self.session
        self.assertTrue(s.ready)
        self.assertFalse(s.start)
        s.action_key('fault')
        self.assertEqual(s.fault,'offset')
        self.press(glfw.KEY_SPACE)
        self.assertFalse(s.start or s.paused)
        self.press(glfw.KEY_PERIOD)
        self.assertTrue(s.step and s.paused)
        self.press(glfw.KEY_ENTER)
        self.assertTrue(s.start and not s.paused)
        self.assertFalse(s.step)
        s.ready=False
        s.action_key('fault')
        self.assertEqual(s.fault,'offset')
        self.press(glfw.KEY_N)
        self.assertTrue(s.restart)
        self.assertEqual(s.seed,402)

    def test_background_physics_and_pause(self):
        s=self.session
        s.background_tick=Mock()
        s.wait_model()
        s.background_tick.assert_not_called()
        s.action_key('step')
        s.wait_model()
        s.background_tick.assert_called_once()
        self.assertEqual(s.inference_steps,1)
        s.wait_model()
        s.background_tick.assert_called_once()
