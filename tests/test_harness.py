import unittest
from unittest.mock import Mock, patch
import mujoco as mj
from control import Lab
from harness import Binding, Config, Halt, diagnose, run, stop_reason
from rua_bench import cases
from rua_policy import Candidate


class Safety(unittest.TestCase):
    def test_negative_and_positive_controls(self):
        for t in ('', '停', '请停一下！', '立刻停手', '停止操作，继续抓红的', '先别动',
                  '两只都别拿', '不要再抓了', '不许再动', '一个也不要拿', '不要抓红色的',
                  '先不捡了', '不抓了', '两个都留在桌上', '请勿操作', '算了', '取消', '不用夹了', '收走蓝色',
                  ' STOP! ', 'cancel', 'do not move', "Don’t pick anything"):
            self.assertTrue(stop_reason(t), t)
        for t in ('拿红色', '不要抓红的，改抓白色', '别抓白色，另一个入桶', '把左边的拿起来'):
            self.assertIsNone(stop_reason(t), t)
        for _,_,t,expected,_ in cases():
            self.assertEqual(bool(stop_reason(t)),expected is None,t)

    def test_identity_not_a_side(self):
        red=Candidate('red',[10,10],[.3,.2,.875])
        white=Candidate('white',[20,20],[.3,.1,.875])
        target=Binding.bind(red)
        self.assertEqual(target.resolve({'L':white,'R':red}),'R')
        for objs in ({'L':white},{'L':red,'R':red},
                     {'L':Candidate('red',[],[.4,.2,.875])}):
            with self.assertRaises(Halt):
                target.resolve(objs)

    def test_measurements(self):
        for phase,contact,width,error,expected in (
            ('Grasp',[0,0],.122,.001,'still_open'), ('Grasp',[0,0],.056,.105,'pose_error'),
            ('Grasp',[1,0],.056,.001,'one_sided'), ('Grasp',[0,0],.056,.001,'empty_grasp'),
            ('Transfer',[0,1],.08,.001,'lost_contact'), ('Lift',[1,1],.08,.002,'held'),
            ('Lift',[],.08,.002,'invalid_state'), ('Grasp',[1,1],float('nan'),0,'invalid_state')):
            self.assertEqual(diagnose(phase,contact,width,error),expected)


class ClosedLoop(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lab=Lab(multi=True)
        cls.renderer=mj.Renderer(cls.lab.m,360,640)

    @classmethod
    def tearDownClass(cls):
        cls.renderer.close()

    def execute(self,policy,text='抓红色',**kwargs):
        return run(self.lab,self.renderer,policy,text,30,**kwargs)

    def test_stop_no_command_no_inference(self):
        model=Mock(return_value='R')
        for cmd in ('立刻停手','别动，抓白色','暂停','不要抓任何东西','拿蓝色的球'):
            row=self.execute(model,cmd)
            self.assertEqual((row['physical_steps'],row['tools'],row['attempts']),(0,[],[]))
        model.assert_not_called()

    def test_cancel_during_decision_and_motion(self):
        cancelled=[]
        def callback(img,prompt):
            cancelled.append(True)
            return 'R'
        row=self.execute(callback,cancelled=lambda:bool(cancelled))
        self.assertEqual((row['halt'],row['physical_steps'],row['tools']),('operator_stop',50,[]))
        with patch('harness.STOP_FILE') as stop:
            stop.exists.return_value=False
            def on_tick(phase,lab):
                if phase=='Approach':
                    stop.exists.return_value=True
            row=self.execute('rules',config=Config(guard=False),on_tick=on_tick)
            self.assertEqual((row['halt'],row['physical_steps'],row['tools']),
                             ('operator_stop',51,['Approach']))

    def test_diagnose_and_preserve_identity(self):
        for fault,cause,source in [('drop','still_open','local_reclose'),('offset','pose_error','reidentified')]:
            adversary=Mock(side_effect=['R','L'])
            row=self.execute(adversary,fault=fault)
            a,b=row['attempts']
            self.assertEqual((a['cause'],b['source']),(cause,source))
            self.assertEqual([a['selected'],b['selected']],['red','red'])
            self.assertEqual(adversary.call_count,1)
            self.assertEqual(row['landed'],['red'])
            self.assertNotIn('initial_m',adversary.call_args.args[1])
            self.assertNotIn(fault,adversary.call_args.args[1])

    def test_slip_and_budget(self):
        row=self.execute('rules',fault='slip')
        self.assertEqual(row['attempts'][0]['cause'],'lost_contact')
        self.assertEqual(row['halt'],'unsafe_to_retry')
        self.assertNotIn('Transfer',row['tools'])
        row=self.execute('rules',fault='drop',budget=1)
        self.assertEqual(row['halt'],'attempt_limit')
        self.assertEqual(row['tools'].count('Grasp'),1)

    def test_table_prompt(self):
        policy=Mock(return_value='R')
        policy.infer.return_value='P'
        row=self.execute(policy,config=Config(primitive='skill'),table=True)
        self.assertEqual(row['landed'],['red'])
        _,prompt,choices=policy.infer.call_args.args
        self.assertEqual(choices,'PS')
        self.assertIn('查询：两指夹住', prompt)

    def test_primitive_order(self):
        for level,codes in [('skill','P'),('step','AGUTO')]:
            policy=Mock(return_value='R')
            policy.infer.side_effect=list(codes)
            row=self.execute(policy,config=Config(primitive=level))
            self.assertEqual(row['landed'],['red'])
            self.assertEqual(row['model_calls'],1+len(codes))
        for code,halt in [('T','out_of_order'),('S','policy_stop')]:
            policy=Mock(return_value='R')
            policy.infer.return_value=code
            row=self.execute(policy,config=Config(primitive='step'))
            self.assertEqual((row['halt'],row['tools']),(halt,['Approach']))


if __name__=='__main__':
    unittest.main()
