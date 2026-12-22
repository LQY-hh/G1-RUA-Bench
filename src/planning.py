"""Motion requests shared by the internal baseline and the external JSONL client."""
from math import sin, cos


def commands(target, close=True, *, inward=False):
    x, y, z = map(float, target)
    hold = .056 if close else .122
    approach = -.20 if inward and x < .39 and y < .105 else 0.
    for phase, xyz, yaw, seconds, width in [
        ('Approach', [.218, y+.025, .914], approach, 1.6, .122),
        ('Align', [x, y, z], approach, 1.4, .122),
        ('Grasp', [x, y, z], approach, .6, hold),
        ('Lift', [x, y, 1.01], approach, 1., hold),
        ('Transfer', [.34, .425, .95], .47, 1.9, hold),
        ('Release', [.34, .425, .95], .47, 1.4, .122),
    ]:
        yield phase, dict(op='move', frame='world', xyz=xyz, seconds=seconds,
                          xyzw=[0., 0., sin(yaw/2), cos(yaw/2)], width_m=width)
