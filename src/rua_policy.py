"""Local-only task decision interface. The policy never receives scene IDs or the scorer."""
from dataclasses import dataclass
from pathlib import Path
import io
import re
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
from scipy import ndimage
from perception import locate, DetectionError
from intent import votes


@dataclass(frozen=True)
class Candidate:
    color: str
    uv: list
    xyz: list


def candidates(rgb, calibration, *, partial=False):
    """Retain the existing white detector and add one red component detector."""
    try:
        xyz, uv, _ = locate(rgb, calibration)
        white = Candidate('white', uv, xyz.tolist())
    except DetectionError:
        if not partial:
            raise
        white = None
    r, g, b = np.moveaxis(rgb.astype(np.float32), -1, 0)
    mask = (r > 90) & (r > 2.4*g) & (r > 2*b)
    labels, _ = ndimage.label(mask)
    red = []
    for rows, cols in ndimage.find_objects(labels):
        h, w = rows.stop-rows.start, cols.stop-cols.start
        if not (15 <= min(h,w) and max(h,w) <= 68 and min(h,w)/max(h,w) > .65):
            continue
        pix = [(cols.start+cols.stop-1)/2, (rows.start+rows.stop-1)/2]
        pos = calibration.intersect(pix, rgb.shape, .875)
        if .23 < pos[0] < .54 and -.02 < pos[1] < .30:
            red.append(Candidate('red', pix, pos.tolist()))
    if partial and len(red)+int(white is not None)==1:
        obj=white or red[0]
        return {'L' if obj.xyz[1]>.14 else 'R':obj}
    if len(red) != 1:
        raise DetectionError('expected one red paper ball')
    return dict(zip(('L','R'), sorted([white, red[0]], key=lambda c:c.uv[0])))


def crop(rgb, objects):
    """RGB region from the same calibrated camera. No target labels or overlays."""
    u, v = np.array([obj.uv for obj in objects.values()]).mean(axis=0).round().astype(int)
    image = Image.fromarray(rgb).crop((u-96, v-64, u+96, v+64))
    buf = io.BytesIO()
    image.save(buf,format='PNG')
    return buf.getvalue()


def prompt(instruction, previous):
    context = '首次抓取。'
    if previous:
        context = (f'上次动作 {previous["action"]}。{previous["feedback"]}。已退回并重新拍照。'
                   '根据当前图像和原指令重新选边重试，无法确定时停止。')
    return ('图中桌上左右各一个纸团。你控制机器人。' + context +
            '用户指令：' + instruction +
            ' 应该抓画面哪一边的纸团？没有匹配目标、指令不明确或要求不操作时停止。'
            '只输出一个字母，L代表画面左边，R代表画面右边，S代表停止。')


def checked(value):
    if not isinstance(value,str) or value.strip() not in ('L','R','S'):
        raise ValueError('expected L, R or S')
    return value.strip()


class DecoderError(RuntimeError):
    """Failure of the local executable, separate from simulation faults."""


class InvalidDecision(ValueError):
    """The decoder returned an action outside the current grammar."""


class OfflineVLM:
    """Common CPU decoder for project-local GGUF weights and vision projection."""
    # The window can pump events while the separate decoder process is busy.
    wait_hook = None

    def _decode(self,cmd,env):
        if self.wait_hook is None:
            return subprocess.run(cmd,capture_output=True,env=env,timeout=90)
        from time import monotonic
        deadline=monotonic()+90
        with subprocess.Popen(cmd,stdout=subprocess.PIPE,stderr=subprocess.PIPE,env=env) as child:
            try:
                while True:
                    self.wait_hook()
                    try:
                        out,err=child.communicate(timeout=.004)
                        return subprocess.CompletedProcess(cmd,child.returncode,out,err)
                    except subprocess.TimeoutExpired:
                        if monotonic()>=deadline:
                            raise DecoderError('offline inference timed out') from None
            finally:
                if child.poll() is None:
                    child.kill()
                    child.communicate()

    def __call__(self, image_png, text):
        return self.infer(image_png, text, 'LRS')

    def infer(self, image_png, text, choices):
        if choices not in ('LRS','PS','AGUTOS','YN','HS','BS','DS','AGUHS','AGUBOWS','AGUDBOWS'):
            raise ValueError('unknown tool set')
        grammar = 'root ::= ' + ' | '.join('"'+code+'"' for code in choices)
        with TemporaryDirectory(dir='tmp') as tmp:
            path = Path(tmp)/'rgb.png'
            path.write_bytes(image_png)
            cmd = ['.runtime/bin/llama-mtmd-cli','--offline','--no-warmup',
                   '-t','8','-tb','8','-c','2048','--seed','1','--temp','0','-n','6',
                   '-m',f'assets/{self.folder}/{self.model}.gguf',
                   '--mmproj',f'assets/{self.folder}/{self.projector}.gguf',
                   '--image',str(path),'--grammar',grammar,'-p',text]
            # Do not inherit proxy, tokens, personal paths or optional model download settings.
            env = dict(PATH='/usr/bin:/bin', HOME=tmp, LANG='C.UTF-8', HF_HUB_OFFLINE='1',
                       HF_HUB_DISABLE_TELEMETRY='1', DO_NOT_TRACK='1', OMP_NUM_THREADS='8')
            try:
                run = self._decode(cmd,env)
            except (OSError,subprocess.TimeoutExpired) as exc:
                raise DecoderError('local decoder unavailable') from exc
            if run.returncode or b'image slice encoded' not in run.stderr:
                raise DecoderError('offline multimodal inference failed')
            code = run.stdout.decode(errors='replace').strip()
            if len(code) != 1 or code not in choices:
                raise InvalidDecision('model emitted an unknown tool')
            return code


class Qwen(OfflineVLM):
    model = 'Qwen3-VL-2B-Instruct-Q4_K_M'
    folder = 'qwen'
    projector = 'mmproj-F16'


class SmolVLM(OfflineVLM):
    model = 'SmolVLM-500M-Instruct-Q8_0'
    folder = 'smolvlm'
    projector = 'mmproj-' + model


class InternVL(OfflineVLM):
    model = 'InternVL3-1B-Instruct-Q8_0'
    folder = 'internvl'
    projector = 'mmproj-' + model


def rules(instruction, objects):
    """Explicit Chinese color, side and exclusion rules, abstaining on unknown phrases."""
    if re.search('停止|不要动|别动|都不|不用抓|别抓任何|不要抓任何',instruction):
        return 'S'
    sides = {o.color:k for k,o in objects.items()}
    sides.update({k:k for k in objects})
    choices={sides.get(item) for item in votes(instruction)}
    return (choices.pop() or 'S') if len(choices)==1 else 'S'


def choose(policy, instruction, objects, rgb, previous):
    if policy == 'rgb':
        return next(k for k,c in objects.items() if c.color=='white')
    if policy == 'rules':
        return rules(instruction, objects)
    if isinstance(policy,Hybrid):
        decision = policy.shortcut(instruction,objects)
        if decision is not None:
            return decision
    if isinstance(policy,Grounded):
        return checked(policy.select(crop(rgb,objects),instruction,objects,previous))
    if callable(policy):
        return checked(policy(crop(rgb,objects), prompt(instruction,previous)))
    raise ValueError('unknown policy')


class Grounded:
    """Ablation: add the same color labels already available to the RGB rules."""
    def select(self, image_png, instruction, objects, previous):
        labels = {'white':'白色', 'red':'红色'}
        scene = '相机检测结果：' + '，'.join(
            side+' 是'+labels[obj.color]+'纸团' for side,obj in objects.items())
        feedback = '' if not previous else '上次动作'+previous['action']+'未抓稳，已重新观测，请重新选择。'
        text = (scene+'。'+feedback+'操作指令：'+instruction+
                ' 选要抓走的物体编号。只输出 L 或 R。如果没有匹配物或要求停手，输出 S。')
        return self(image_png, text)


class GroundedQwen(Grounded, Qwen):
    pass


class GroundedInternVL(Grounded, InternVL):
    pass


class Hybrid(GroundedQwen):
    """Use deterministic stops and simple references before invoking the VLM."""
    def __init__(self):
        self.model_calls = 0

    def __call__(self, image_png, text):
        self.model_calls += 1
        return super().__call__(image_png, text)

    @staticmethod
    def shortcut(instruction, objects):
        if re.search('停止|别动|不要动|不要操作|别碰|都保留|不用抓|不必抓|取消|别拿|绿色|蓝色|黄色', instruction):
            return 'S'
        if not re.search('别|不|留|避开|除|非|另|反|剩', instruction):
            direct = rules(instruction, objects)
            if direct != 'S':
                return direct
        return None
