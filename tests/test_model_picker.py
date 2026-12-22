from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
import subprocess

import glfw
from harness import Halt
from live_rua import Session
from model_picker import OPTIONS, ModelPicker, available, make_policy
from rua_policy import OfflineVLM


class ModelSelection(TestCase):
    def setUp(self):
        self.s=Session.__new__(Session)
        self.s.picker=ModelPicker('qwen')
        self.s.reset()
        self.s.clean=True
        self.s.args=SimpleNamespace(policy='qwen')

    def press(self,k):
        self.s.key(None,k,0,glfw.PRESS,0)

    def test_next_call_only(self):
        s=self.s
        name,old=s.bind_policy()
        self.assertEqual(name,'qwen')
        self.press(glfw.KEY_M)
        self.assertFalse(s.clean)
        self.press(glfw.KEY_DOWN)
        self.press(glfw.KEY_ENTER)
        self.assertEqual(s.picker.selected,'internvl')
        self.assertIs(s.bound_policy,old)
        self.assertFalse(s.start)
        name,new=s.bind_policy()
        self.assertEqual(name,'internvl')
        self.assertEqual(new.wait_hook,s.wait_model)
        self.assertNotEqual(new.model,old.model)
        self.assertIs(s.bind_policy()[1],new)
        s.reset()
        self.assertIsNone(s.bound_policy)
        self.assertEqual(s.picker.selected,'internvl')

    def test_escape_cancel_and_stop(self):
        self.press(glfw.KEY_M)
        self.press(glfw.KEY_DOWN)
        self.press(glfw.KEY_ESCAPE)
        self.assertIsNone(self.s.picker.cursor)
        self.assertEqual(self.s.picker.selected,'qwen')
        self.press(glfw.KEY_M)
        self.press(glfw.KEY_F12)
        self.assertTrue(self.s.stop)
        self.assertIsNone(self.s.picker.cursor)

    def test_missing_projection_disables_policy(self):
        with patch('model_picker.Path.is_file',return_value=False):
            self.assertFalse(available('qwen'))
            self.assertTrue(available('rules'))
            self.press(glfw.KEY_M)
            self.s.action_key('option1')
            self.assertEqual(self.s.picker.selected,'qwen')
            with self.assertRaisesRegex(Halt,'model_missing'):
                self.s.bind_policy()
            self.press(glfw.KEY_DOWN)
            self.assertEqual(OPTIONS[self.s.picker.cursor],'rules')

    def test_model_choices_and_baselines(self):
        for name in OPTIONS:
            policy=make_policy(name)
            self.assertTrue(available(name))
            if name in ('rules','rgb'):
                self.assertEqual(name,policy)
            else:
                self.assertIsInstance(policy,OfflineVLM)

    def test_script_uses_project_directory(self):
        script=Path('start.sh').resolve()
        proc=subprocess.run([str(script),'--help'],cwd='tmp',capture_output=True,check=True)
        self.assertIn(b'internvl',proc.stdout)
        proc=subprocess.run([str(script),'invalid-model'],cwd='tmp',capture_output=True)
        self.assertNotEqual(proc.returncode,0)
        self.assertIn(b'invalid choice',proc.stderr)
