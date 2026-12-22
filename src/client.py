"""Example local RUA policy. Runs in a separate process with only JSON and RGB."""
import json
import subprocess
import numpy as np
from PIL import Image
from perception import Calibration, locate
from planning import commands


def act(request, inward=False):
    frame = request(dict(op='camera'))
    with Image.open(frame['images']['head']) as image:
        xyz, uv, area = locate(np.asarray(image), Calibration(**frame['calibration']['head']))
    print(json.dumps(dict(pixel=uv, area_px=area, target_m=xyz.tolist())))
    for phase, cmd in commands(xyz, inward=inward):
        state = request(cmd)
        print(phase, state['left_contact'], state['score'])
        if phase in ('Grasp','Lift') and not all(state['left_contact']):
            print('Missing finger contact. Stopping this attempt.')
            break
    return state['score']


def demo(seed, inward=False):
    with subprocess.Popen(['./run','serve'], text=True, stdin=subprocess.PIPE,
                          stdout=subprocess.PIPE) as proc:
        def request(message):
            print(json.dumps(message), file=proc.stdin, flush=True)
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError('simulation server disconnected')
            reply = json.loads(line)
            if 'error' in reply:
                raise RuntimeError(reply['error'])
            return reply
        try:
            request(dict(op='reset', seed=seed))
            return act(request, inward)
        finally:
            if proc.poll() is None:
                print('{"op":"quit"}', file=proc.stdin, flush=True)
