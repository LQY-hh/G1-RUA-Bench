from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock

import glfw
import mujoco as mj
from action_tasks import PRESETS, instruction, rgb_choice, shift_clear, extend_plan
from control import Lab
from harness import Config,run,make_plan
from live_rua import Session
from model_picker import ModelPicker
from rua_policy import choose


def session():
    s=Session.__new__(Session)
    s.args=SimpleNamespace(instruction=instruction('bin','red'))
    s.picker=ModelPicker('rgb')
    s.speed=1.
    s.reset()
    s.service=Mock()
    return s


class Menu(TestCase):
    def test_selection_and_stop(self):
        s=session()
        s.key(None,glfw.KEY_T,0,glfw.PRESS,0)
        s.key(None,glfw.KEY_DOWN,0,glfw.PRESS,0)
        s.key(None,glfw.KEY_ENTER,0,glfw.PRESS,0)
        self.assertEqual(s.instruction,instruction('bin','white'))
        self.assertFalse(s.start)
        s.ready=False
        s.action_key('tasks')
        self.assertIsNone(s.task_cursor)
        s.done=True
        s.action_key('tasks')
        s.action_key('preset6')
        self.assertTrue(s.restart)
        s.reset()
        self.assertEqual((s.task,s.preset),('shift','red'))
        s.action_key('tasks')
        s.key(None,glfw.KEY_F12,0,glfw.PRESS,0)
        self.assertIsNone(s.task_cursor)
        self.assertTrue(s.stop)

    def test_rgb_no_default(self):
        objects={'R':SimpleNamespace(color='white'),'L':SimpleNamespace(color='red')}
        for task,color in PRESETS:
            self.assertEqual(rgb_choice(objects,instruction(task,color)),'L' if color=='red' else 'R')
        self.assertEqual(rgb_choice(objects,'捡起来'),'S')
        self.assertEqual(rgb_choice({'R':objects['R']},'拿红色'),'S')
        self.assertEqual(choose('rgb','拿红色',objects,None,None),'R')  # historical benchmark

    def test_shift_clearance(self):
        def check(x,y,other):
            obj=SimpleNamespace(color='white',xyz=[x,y,.875])
            objects={'L':obj,'R':SimpleNamespace(color='red',xyz=other)}
            return shift_clear(obj,objects,extend_plan(make_plan(obj),'shift'))
        self.assertTrue(check(.406,.215,[.406,.073,.875]))
        self.assertFalse(check(.345,.215,[.406,.073,.875]))
        self.assertFalse(check(.406,.215,[.324,.20,.875]))
        self.assertFalse(check(.406,.25,[.406,.073,.875]))

    def test_hover_and_enter_select_same_strategy(self):
        s=session()
        s.ui=SimpleNamespace(button_at=lambda x,y:'option6',projection=None)
        s.window=s.hand=None
        s.action_key('models')
        from unittest.mock import patch
        with patch('glfw.set_cursor'):
            s.motion(20,50)
        s.key(None,glfw.KEY_ENTER,0,glfw.PRESS,0)
        self.assertEqual(s.picker.selected,'rules')


class Actions(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lab=Lab(multi=True)
        cls.renderer=mj.Renderer(cls.lab.m,360,640)

    @classmethod
    def tearDownClass(cls):
        cls.renderer.close()

    def trial(self,task,color,policy='rgb',level='skill',fault='none'):
        lab=self.lab
        lab.reset(403)
        s=session()
        s.lab=lab
        return run(lab,self.renderer,policy,instruction(task,color),403,task=task,
                   config=Config(primitive=level),fault=fault,operator=s,on_tick=s.tick,table=True)

    def test_seed_403_correct_first_choice(self):
        r=self.trial('bin','red')
        self.assertEqual(r['landed'],['red'])
        self.assertEqual([c['kind'] for c in r['calls']],['target','tool'])
        self.assertEqual(r['model_calls'],0)
        self.assertTrue(r['success'])

    def test_hold_with_contact_and_no_release(self):
        r=self.trial('lift','white','rules')
        self.assertGreaterEqual(r['task_metrics']['held_steps'],50)
        self.assertNotIn('Release',r['tools'])
        self.assertTrue(r['success'])

    def test_return_skill(self):
        policy=Mock(return_value='L')
        policy.infer.return_value='B'
        r=self.trial('return','red',policy)
        self.assertNotIn('桶',policy.infer.call_args.args[1])
        self.assertEqual(policy.infer.call_args.args[2],'BS')
        self.assertTrue(r['success'])
        self.assertLessEqual(r['task_metrics']['error_m'],.03)
        self.assertEqual(r['landed'],[])

    def test_shift_step(self):
        r=self.trial('shift','white',level='step')
        self.assertTrue(r['success'])
        self.assertEqual(''.join(c['answer'] for c in r['calls']),'RAGUDBOW')
        self.assertGreaterEqual(r['task_metrics']['travel_m'],.045)
        self.assertGreaterEqual(r['task_metrics']['stable_steps'],25)

    def test_stop_cannot_pass(self):
        policy=Mock(return_value='L')
        policy.infer.return_value='S'
        r=self.trial('shift','red',policy)
        self.assertFalse(r['success'])
        self.assertEqual(r['halt'],'policy_stop')
        self.assertNotIn('Shift',r['tools'])
