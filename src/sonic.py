"""GEAR-SONIC release checkpoint, G1 mode, ordered histories (oldest first)."""
import numpy as np
import onnxruntime as ort

ort.disable_telemetry_events()
# Reference: NVlabs GR00T-WholeBodyControl, policy_parameters.hpp.
ORDER = np.array([0,6,12,1,7,13,2,8,14,3,9,15,22,4,10,16,23,5,11,17,24,18,25,19,26,20,27,21,28])
INV = np.argsort(ORDER)
HOME = np.array([-.312,0,0,.669,-.363,0]*2 + [0,0,0] + [.2,.2,0,.6,0,0,0] + [.2,-.2,0,.6,0,0,0])
TYPES = [2,2,1,2,0,0]*2 + [1,0,0] + [0,0,0,0,0,3,3]*2
INERTIA = np.array([.003609725,.010177520,.025101925,.00425])[TYPES]
GAIN = np.ones(29)
GAIN[[4,5,10,11,13,14]] = 2
KP = INERTIA * (20*np.pi)**2 * GAIN
KD = INERTIA * (80*np.pi) * GAIN
SCALE = .25 * np.array([25,88,139,5])[TYPES] * GAIN / KP


class Sonic:
    def __init__(self):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        def session(name, inp, out):
            net = ort.InferenceSession(f'assets/sonic/model_{name}.onnx', options,
                                       providers=['CPUExecutionProvider'])
            if net.get_inputs()[0].shape != [1, inp] or net.get_outputs()[0].shape != [1,out]:
                raise RuntimeError('Wrong SONIC release or tensor dimensions')
            return net
        self.encoder = session('encoder',1762,64)
        self.decoder = session('decoder',994,29)
        self.reset()

    def reset(self):
        self.hist = None
        self.last = np.zeros(29)
        self.steps = 0

    def predict(self, rot, omega, q, dq, ref, ref_vel=None):
        """World-up reference. ref is 10 x 29 at 100 ms spacing in URDF order."""
        enc = np.zeros((1,1762), np.float32)
        enc[0,4:294] = ref[:,ORDER].ravel()
        if ref_vel is not None:
            enc[0,294:584] = ref_vel[:,ORDER].ravel()
        enc[0,601:661] = np.tile(rot.T[:,:2].ravel(),10)
        token = self.encoder.run(None,{'obs_dict':enc})[0]
        fields = [omega, (q-HOME)[ORDER], dq[ORDER], self.last, -rot[2]]
        if self.hist is None:
            self.hist = [np.tile(f,(10,1)) for f in fields]
        for h, new in zip(self.hist,fields):
            h[:-1] = h[1:]
            h[-1] = new
        obs = np.concatenate([token.ravel()] + [h.ravel() for h in self.hist])
        self.last = self.decoder.run(None,{'obs_dict':obs[None].astype(np.float32)})[0][0]
        if not np.isfinite(self.last).all():
            raise FloatingPointError('Invalid SONIC action')
        self.steps += 1
        return HOME + self.last[INV]*SCALE
