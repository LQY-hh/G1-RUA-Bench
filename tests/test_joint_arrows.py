"""Screen directions use local joint motion, independent of global robot motion."""
from unittest import TestCase
import numpy as np
from joint_arrows import arrow_path


class Directions(TestCase):
    def test_reversing_joint_travel_reverses_path(self):
        for slide in (True,False):
            args=(np.array([80.,30.]),np.array([.5,-.5]),-.5,slide)
            np.testing.assert_allclose(arrow_path(*args,True),arrow_path(*args,False)[::-1])

    def test_hinge_viewed_from_opposite_sides(self):
        # Screen y goes down. Positive rotation about an axis pointing at
        # the viewer must run counter-clockwise on the display.
        for facing in (1.,-1.):
            arc=arrow_path(np.zeros(2),np.zeros(2),facing,False,False)
            u,v=arc[:-1],arc[1:]
            self.assertTrue(np.all(facing*(u[:,0]*v[:,1]-u[:,1]*v[:,0])<0))

    def test_front_arc_and_slide_follow_camera(self):
        for sign in (-1,1):
            up=np.array([0.,-sign])
            arc=arrow_path(np.zeros(2),up,0.,False,False)
            self.assertGreater(sign*(arc[-1,0]-arc[0,0]),0)
            slide=arrow_path(np.zeros(2),up,0.,True,False)
            self.assertGreater(np.dot(slide[1]-slide[0],up),0)
        self.assertIsNone(arrow_path(np.zeros(2),np.zeros(2),1.,True,False))

    def test_closing_fingers_converge(self):
        for side in (-1,1):
            center=np.array([side*30.,0.])
            start,end=arrow_path(center,np.array([side,0.]),0.,True,True)
            self.assertLess(abs(end[0]),abs(start[0]))
