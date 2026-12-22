"""Regression coverage for physical contacts, operator input and intent handling."""
from contextlib import redirect_stderr
import io
from types import SimpleNamespace as NS
from unittest import TestCase
from unittest.mock import patch
import numpy as np
from action_tasks import TaskJudge
from control import Lab,PhysicsError
from harness import run,stop_reason
from intent import explicit_color
from live_rua import Session
from main import main
from multitask import Judge
from rua_bench import cases
from rua_policy import rules
from scene import BIN


class Intent(TestCase):
    def test_negative_alone_and_contradictions(self):
        objects={'L':NS(color='red'),'R':NS(color='white')}
        for text in ('不抓红色','白色留着','红色的不要拿','红色留在桌上','不要抓红色，抓红色'):
            with self.subTest(text=text):
                self.assertTrue(stop_reason(text))
                self.assertEqual(rules(text,objects),'S')

    def test_explicit_replacement(self):
        self.assertIsNone(stop_reason('不要抓红色，抓白色'))
        self.assertEqual(explicit_color('不要抓红色，抓白色'),'white')
        self.assertEqual(explicit_color('discard the white paper in the colored bin'),'white')
        self.assertIsNone(explicit_color('colored paper'))

    def test_exclusion_and_position_on_both_layouts(self):
        for seed,group,text,target,_ in cases():
            white='L' if seed%2==0 else 'R'
            objects={side:NS(color='white' if side==white else 'red') for side in 'LR'}
            if group in ('color','side','exclude'):
                with self.subTest(seed=seed):
                    self.assertFalse(stop_reason(text))
                    self.assertEqual(objects[rules(text,objects)].color,target)


class PhysicalJudgement(TestCase):
    def setUp(self):
        names=('ball_red','ball','left_outer','left_inner','bin_bottom')
        geom={name:NS(id=i) for i,name in enumerate(names)}
        self.red=NS(xpos=np.array([.4,.15,.99]))
        self.white=NS(xpos=np.array([.4,.05,.875]))
        self.lab=NS(m=NS(geom=geom.get),grip=.061,
                    d=NS(contact=[],body={'red':self.red,'paper':self.white}.get))
        self.judge=Judge(self.lab)

    def test_live_request_is_independent_of_policy_selection(self):
        objects={'L':NS(color='red'),'R':NS(color='white')}
        for text in ('抓左边的','白色的留在桌上，把另一个放进桶里。'):
            judge=TaskJudge(self.lab,'bin',text)
            self.assertTrue(judge.resolve_request(objects))
            self.assertEqual(judge.requested,'red')
            judge.bind('white',[])
            judge.stage['white']=100
            self.assertFalse(judge.success())
        self.assertFalse(TaskJudge(self.lab,'bin','抓右边的红色').resolve_request(objects))

    def test_split_contacts(self):
        self.lab.d.contact=[NS(geom=[0,2]),NS(geom=[1,3])]
        self.judge.update()
        self.assertFalse(all(self.lab.contacts))
        self.judge.color='white'
        self.judge.update()
        self.assertEqual(self.lab.contacts,[False,True])
        self.lab.d.contact=[NS(geom=[0,2]),NS(geom=[0,3])]
        self.judge.update()
        self.assertFalse(any(self.lab.contacts))

    def test_result_requires_ball_still_inside(self):
        j=self.judge
        self.red.xpos[:]=BIN+[0,0,.32]
        self.lab.d.contact=[NS(geom=[0,2]),NS(geom=[0,3])]
        j.update()
        self.lab.d.contact=[]
        j.update()
        self.red.xpos[2]=.065
        self.lab.d.contact=[NS(geom=[0,4])]
        for _ in range(20):
            j.update()
        self.assertEqual(j.landed(),['red'])
        self.red.xpos[:]=[.4,.2,.875]
        self.lab.d.contact=[]
        j.update()
        self.assertFalse(j.landed())
        self.assertEqual(j.streak['red'],0)

    def test_click_is_not_a_drag(self):
        s=Session.__new__(Session)
        s.reset()
        s.lab=self.lab
        s.target('red','L',1,'decision')
        s.manual=[dict(drag='red'),dict(release='red')]
        self.assertFalse(s.target_moved('red'))
        self.red.xpos[0]+=.007
        self.assertTrue(s.target_moved('red'))
        s.manual=[dict(drag='white')]
        self.assertFalse(s.target_moved('red'))

    def test_fault_latches_until_reset(self):
        lab=Lab(multi=True)
        lab.d.qpos[2]=.45
        s=Session.__new__(Session)
        s.reset()
        r=run(lab,None,'rules','抓红色',403,operator=s)
        self.assertEqual(r['halt'],'physics_error')
        self.assertFalse(r['success'])
        self.assertFalse(r['tools'])
        lab.d.qpos[2]=.8
        with self.assertRaises(PhysicsError):
            lab.tick()
        lab.reset(403)
        lab.tick()
        self.assertEqual(lab.sonic.steps,1)


class CommandLine(TestCase):
    def test_task_primitive_with_live_defaults(self):
        args=['run','rua','--live','--primitive','skill','--table','--primitive','task']
        with patch('sys.argv',args),patch('rua_demo.demo') as demo:
            main()
            parsed=demo.call_args.args[0]
            self.assertEqual(parsed.primitive,'task')
            self.assertFalse(parsed.table)

    def test_reject_invalid_cli_before_launch(self):
        for args in (['rua','--live','--seed','-1'],['benchmark','--seed',str(2**32-1),'--count','2'],
                     ['rua','--live','--instruction','a'*257],['vlm-bench','--workers','0']):
            with self.subTest(args=args),patch('sys.argv',['run',*args]),redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as e:
                    main()
                self.assertEqual(e.exception.code,2)
