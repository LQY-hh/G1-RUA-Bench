"""Live recovery decisions use a new camera frame and the last confirmed identity."""
from intent import explicit_color
import numpy as np
from rua_policy import crop, checked
from multitask import NAMES

COLORS={'red':'红','white':'白'}
WHY={'conflict':'首次选物与颜色要求不一致','single':'桌面上仅有一个候选物','moved':'目标位置改变','lost_contact':'纸团滑落','empty_grasp':'空抓',
     'one_sided':'只有一侧接触','pose_error':'末端偏位','still_open':'未闭爪'}


def on_table(lab,color):
    # A simulation contact interlock. Never forward simulator positions to the model.
    name,geom=NAMES[color]
    ball=lab.m.geom(geom).id
    table=lab.m.geom('stool').id
    return (any(ball in c.geom and table in c.geom for c in lab.d.contact)
            and np.linalg.norm(lab.d.joint(name+'_free').qvel[:3])<.12)


def decide_recovery(policy,image,objects,instruction,color,cause):
    """Pick a new reach or abstain. The caller independently verifies color and support."""
    if not callable(policy):
        return next((k for k,v in objects.items() if v.color==color),'S')
    scene='，'.join(f'{side} 是{COLORS[obj.color]}色纸团' for side,obj in objects.items())
    text=(f'机器人反馈：{WHY.get(cause,"抓取失败")}。已重新拍照。任务：{instruction}'
          f'目标锁定为{COLORS[color]}色。相机检测结果：{scene}。选择恢复动作：'
          'L 重新靠近并抓取左边物体，R 重新靠近并抓取右边物体，S 目标不在桌上，停止。只输出动作字母。')
    return checked(policy(crop(image,objects),text))
