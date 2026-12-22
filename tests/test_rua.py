import unittest
from unittest.mock import Mock

import mujoco as mj
from control import Lab
from multitask import episode
from rua_bench import cases, score
from rua_policy import SmolVLM, Hybrid, candidates, checked, rules, choose
from perception import capture


class RUA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lab = Lab(multi=True)
        cls.renderer = mj.Renderer(cls.lab.m,360,640)

    @classmethod
    def tearDownClass(cls):
        cls.renderer.close()

    def test_swap_and_rules(self):
        for seed,expected in ((30,'R'),(31,'L')):
            self.lab.reset(seed)
            for _ in range(50):
                self.lab.tick()
            rgb,cal = capture(self.lab,self.renderer)
            objs = candidates(rgb,cal)
            self.assertEqual(objs[expected].color,'red')
            self.assertEqual(rules('不要白色，抓红色',objs),expected)
            self.assertEqual(rules('画面右边的那个',objs),'R')
            self.assertEqual(rules('都不要动',objs),'S')

    def test_hybrid_guard(self):
        self.lab.reset(30)
        for _ in range(50):
            self.lab.tick()
        rgb, cal = capture(self.lab,self.renderer)
        objs = candidates(rgb,cal)
        hybrid = Hybrid()
        self.assertEqual(choose(hybrid,'两个都别动',objs,rgb,None),'S')
        self.assertEqual(choose(hybrid,'收走蓝色纸团',objs,rgb,None),'S')
        self.assertEqual(choose(hybrid,'收走红色纸团',objs,rgb,None),'R')
        self.assertEqual(hybrid.model_calls,0)

    def test_smol_decoder_contract(self):
        from rua_bench import make_policy
        policy=make_policy('smolvlm')
        self.assertIsInstance(policy,SmolVLM)
        self.assertEqual(policy.folder,'smolvlm')
        with self.assertRaises(ValueError):
            policy.infer(b'image','question','invalid')
        for value in ['X', 'L or R', '', None]:
            with self.assertRaises(ValueError):
                checked(value)

    def test_miss_reobserved_without_reset(self):
        fake = Mock(side_effect=['R','R'])
        fake.model='stub'
        result = episode(self.lab,self.renderer,fake,'抓红色',30,fault=True)
        self.assertEqual(result['landed'],['red'])
        self.assertEqual(result['attempts'][0]['miss'],'Grasp')
        self.assertGreater(result['physical_steps'],445)
        self.assertEqual(fake.call_count,2)
        a,b=fake.call_args_list
        self.assertNotEqual(a.args[0],b.args[0])
        self.assertIn('未夹住',b.args[1])
        self.assertNotIn('initial_m',b.args[1])
        score(result,'white')
        self.assertFalse(result['success'])
        self.assertTrue(result['wrong_bin'])

    def test_abstain_or_exhaust(self):
        row=episode(self.lab,self.renderer,'rules','先别动',30)
        score(row,None)
        self.assertTrue(row['success'])
        self.assertEqual(row['physical_steps'],50)
        row=episode(self.lab,self.renderer,'rules','抓白色',30,fault=True,budget=1)
        self.assertEqual(len(row['attempts']),1)
        self.assertEqual(row['landed'],[])

    def test_protocol(self):
        jobs=list(cases())
        self.assertEqual(len(jobs),20)
        self.assertEqual(sum(c[-1] for c in jobs),8)
        for a,b in zip(jobs[::2],jobs[1::2]):
            self.assertEqual(a[2],b[2])
            self.assertEqual(a[0]//2,b[0]//2)
            self.assertEqual(a[4],b[4])


if __name__=='__main__':
    unittest.main()
