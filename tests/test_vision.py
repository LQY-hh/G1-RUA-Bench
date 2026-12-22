import json
import unittest
import numpy as np
import mujoco as mj
from control import Lab
from scene import BALL, paper_start
from experiment import evaluate
from perception import capture, Calibration, locate, DetectionError
from planning import commands


class VisionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lab = Lab()
        cls.renderer = mj.Renderer(cls.lab.m, 360, 640)

    @classmethod
    def tearDownClass(cls):
        cls.renderer.close()

    def test_seeded_reset_and_bounds(self):
        for seed in range(1000):
            p = paper_start(seed)
            self.assertLessEqual(np.linalg.norm(p - BALL), .068)
            self.assertEqual(p[2], BALL[2])
        lab = self.lab
        for seed in [105, 0, None, 105]:
            lab.reset(seed)
            np.testing.assert_allclose(lab.d.body('paper').xpos, paper_start(seed))
        for seed in [True, -1, 2**32, 1.5]:
            with self.assertRaises(ValueError):
                lab.reset(seed)

    def test_rgb_calibration(self):
        lab = self.lab
        for seed in [0, 4, 105, 117]:
            lab.reset(seed)
            for _ in range(50):
                lab.tick()
            rgb, cal = capture(lab, self.renderer)
            copy = Calibration(**json.loads(json.dumps(vars(cal))))
            xyz, _, _ = locate(rgb, copy)
            self.assertLess(np.linalg.norm(xyz-lab.d.body('paper').xpos), .008)
            with self.assertRaises(DetectionError):
                locate(np.zeros_like(rgb), copy)

    def test_plan_uses_estimate(self):
        p = [.352, .187, .875]
        goals = dict(commands(p))
        self.assertEqual(goals['Grasp']['xyz'], p)
        self.assertEqual(goals['Lift']['xyz'][:2], p[:2])
        self.assertNotEqual(goals['Release']['xyz'], p)

    def test_inward_only_changes_near_grasps(self):
        near = [.37, .09, .875]
        inward = dict(commands(near, inward=True))
        plain = dict(commands(near))
        self.assertNotEqual(inward['Grasp']['xyzw'], plain['Grasp']['xyzw'])
        self.assertEqual(inward['Release'], plain['Release'])
        self.assertEqual(list(commands(BALL, inward=True)), list(commands(BALL)))

    def test_paired_scene(self):
        fixed = evaluate(self.lab, self.renderer, 105, 'fixed')
        rgb = evaluate(self.lab, self.renderer, 105, 'rgb')
        self.assertEqual(fixed['initial_m'], rgb['initial_m'])
        self.assertLess(fixed['score'], 100)
        self.assertEqual(rgb['score'], 100)
        self.assertEqual(rgb['sonic_steps'], 445)


if __name__ == '__main__':
    unittest.main()
