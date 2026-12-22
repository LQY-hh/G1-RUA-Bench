import json
import unittest
import sys
from unittest.mock import patch
from io import StringIO
from contextlib import redirect_stdout
import numpy as np
from PIL import Image
from control import Lab
from scene import BALL, BIN, INNER, R
from task import baseline, motion, serve


class Physics(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lab = Lab()

    def setUp(self):
        self.lab.reset()

    def test_free_base_and_contact(self):
        lab = self.lab
        self.assertEqual(lab.m.neq, 0)
        self.assertEqual(lab.m.nu, 33)
        self.assertEqual(lab.m.nq, 47)
        stages = {}
        for phase, state in baseline(lab):
            stages.setdefault(state["score"], phase)
            np.testing.assert_array_equal(lab.d.xfrc_applied, 0.)
            np.testing.assert_array_equal(lab.d.qfrc_applied, 0.)
        self.assertEqual(list(stages), [0, 25, 50, 75, 100])
        self.assertEqual(lab.sonic.steps, 445)
        self.assertGreater(lab.min_z, .70)
        self.assertGreater(np.linalg.norm(lab.sonic.last), .01)
        self.assertTrue(lab.released)
        p = lab.d.body("paper").xpos
        self.assertLess(np.linalg.norm(p[:2]-BIN[:2]), INNER-R)
        self.assertLess(p[2], .10)

    def test_no_grasp(self):
        for _, state in baseline(self.lab, close=False):
            self.assertEqual(state["score"], 0)
        np.testing.assert_allclose(self.lab.d.body("paper").xpos, BALL, atol=.001)

    def test_invalid_action(self):
        for xyz in [[0, 0, 0], [.3, float('nan'), .95], [.3, .1]]:
            cmd = dict(op='move', xyz=xyz, xyzw=[0,0,0,1], width_m=.11, seconds=1, frame='world')
            with self.assertRaises(ValueError):
                list(motion(self.lab, cmd))
        self.assertEqual(self.lab.sonic.steps, 0)

    def test_stdio(self):
        msgs = [dict(op="reset"), dict(op="observe"), dict(op="camera"),
                dict(op="move",frame="pelvis",xyz=[.22,.16,.14],xyzw=[0,0,0,1],
                     width_m=.122,seconds=1.6), dict(op='invalid'), dict(op="quit")]
        stdin = StringIO(''.join(json.dumps(c)+'\n' for c in msgs))
        stdout = StringIO()
        with patch.object(sys, 'stdin', stdin), redirect_stdout(stdout):
            serve(self.lab)
        start, observe, cam, moved, err = map(json.loads, stdout.getvalue().splitlines())
        self.assertEqual(start, observe)
        self.assertNotIn('paper_xyz', start)
        self.assertIn('error', err)
        self.assertEqual(moved['sim_s'], 2.6)
        self.assertGreater(moved['left_tcp_world'][2], .85)
        for name in ('head','wrist'):
            with Image.open(cam['images'][name]) as image:
                self.assertEqual(image.size,(640,360))
                self.assertGreater(np.asarray(image).std(),10.)


if __name__ == '__main__':
    unittest.main()
