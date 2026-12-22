"""Build a free-base MJCF from the supplied Unitree URDF and local STL set."""
import tempfile
import xml.etree.ElementTree as ET
import mujoco as mj
import numpy as np
from scipy.spatial import ConvexHull
from sonic import HOME, INERTIA, GAIN

BALL = np.array([.395,.140,.875])
R = .039
BIN = np.array([.325,.425,.695])
INNER = .125
JAW_OFFSET = .155
DARK = '.052 .079 .11 1'
MINT = '.065 .49 .47 1'
STEEL = '.49 .57 .64 1'


def vec(v):
    return ' '.join(map(str,v))


def robot():
    root = ET.parse('assets/g1/g1_29dof.urdf').getroot()
    root.find('mujoco/compiler').set('meshdir', 'assets/g1/meshes')
    ET.SubElement(root,'link',name='world')
    j = ET.SubElement(root,'joint',name='floating_base_joint',type='floating')
    ET.SubElement(j,'parent',link='world')
    ET.SubElement(j,'child',link='pelvis')
    # Replace molded rubber hand visuals, retaining the original palm inertia.
    for side in ('left','right'):
        palm = root.find(f"link[@name='{side}_rubber_hand']")
        palm.remove(palm.find('visual'))
    model = mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
    with tempfile.TemporaryDirectory(dir='tmp') as tmp:
        path = tmp + '/base.xml'
        mj.mj_saveLastXML(path,model)
        scene = ET.parse(path).getroot()
    world = scene.find('worldbody')
    for g in world.iter('geom'):
        if g.get('group') != '1':
            g.set('rgba','0 0 0 0')
        elif g.get('rgba','').startswith('0.2'):
            g.set('rgba',DARK)
        else:
            g.set('rgba','.81 .84 .86 1')
    motors = ET.SubElement(scene,'actuator')
    joints = list(world.iter('joint'))[1:]
    for joint, inertia in zip(joints, INERTIA*GAIN, strict=True):
        joint.set('armature',str(inertia))
        name = joint.get('name')
        ET.SubElement(motors,'motor',name=name,joint=name,ctrllimited='true',
                      ctrlrange=joint.get('actuatorfrcrange'))
    return scene


def geom(body, kind, pos, size, color, visual=False, **kwargs):
    if visual:
        kwargs.update(contype='0',conaffinity='0',mass='0')
    return ET.SubElement(body,'geom',type=kind,pos=vec(pos),size=vec(size),rgba=color,**kwargs)


def grippers(world, motors):
    for side in ('left','right'):
        wrist = world.find(f".//body[@name='{side}_wrist_yaw_link']")
        ET.SubElement(wrist,'site',name=side+'_tcp',pos=f'{JAW_OFFSET} 0 0',size='.002',rgba='0 0 0 0')
        geom(wrist,'box',(.073,0,0),(.029,.069,.025),DARK)
        geom(wrist,'box',(.077,0,.025),(.017,.055,.002),MINT,True)
        for sign,part in [(1,'outer'),(-1,'inner')]:
            name = f'{side}_{part}'
            finger = ET.SubElement(wrist,'body',name=name,pos=vec([0,sign*.008,0]))
            ET.SubElement(finger,'joint',type='slide',axis=f'0 {sign} 0',name=name,
                          range='.003 .063',damping='1.1',armature='.01')
            geom(finger,'box',(.144,0,0),(.041,.008,.025),DARK,name=name,mass='.039',
                 friction='2 .016 .002',condim='6',solref='.005 1',solimp='.95 .99 .001')
            geom(finger,'box',(.142,sign*.008,0),(.038,.002,.021),STEEL,True)
            ET.SubElement(motors,'position',name=name,joint=name,kp='520',kv='6',
                          ctrlrange='.003 .063',forcerange='-10 10')
    torso = world.find(".//body[@name='torso_link']")
    geom(torso,'ellipsoid',(.028,0,.381),(.056,.063,.080),'.055 .10 .135 1',True)
    geom(torso,'ellipsoid',(.076,0,.397),(.014,.044,.016),'.035 .054 .063 1',True)
    for sign in (1,-1):
        geom(torso,'sphere',(.088,sign*.021,.397),(.005,),'.38 .69 .75 1',True)
    ET.SubElement(torso,'camera',name='head',pos='.115 0 .345',xyaxes='0 -1 0 .73 0 .68',fovy='86')
    left = world.find(".//body[@name='left_wrist_yaw_link']")
    ET.SubElement(left,'camera',name='wrist',pos='.048 0 .104',xyaxes='0 -1 0 .68 0 .73',fovy='84')


def paper(scene,world):
    body = ET.SubElement(world,'body',name='paper',pos=vec(BALL))
    ET.SubElement(body,'freejoint',name='paper_free')
    geom(body,'sphere',(0,0,0),(R,),'0 0 0 0',name='ball',mass='.027',condim='6',
         friction='1 .004 .0002',solref='.005 1',solimp='.95 .99 .001')
    # Wrinkled visual surface, separate from the sphere used for contact.
    rng = np.random.default_rng(64)
    p = rng.normal(size=(185,3))
    p /= np.linalg.norm(p,axis=1)[:,None]
    hull = ConvexHull(p)
    faces = hull.simplices.copy()
    for tri in faces:
        a,b,c = p[tri]
        if np.dot(np.cross(b-a,c-a),a)<0:
            tri[1],tri[2] = tri[2],tri[1]
    p *= R*rng.uniform(.83,1.11,(len(p),1))
    ET.SubElement(scene.find('asset'),'mesh',name='crumple',vertex=vec(p.ravel()),face=vec(faces.ravel()))
    ET.SubElement(body,'geom',type='mesh',mesh='crumple',rgba='.99 .965 .88 1',
                  contype='0',conaffinity='0',mass='0')


def room(scene,world,multi=False):
    assets = scene.find('asset')
    ET.SubElement(assets,'texture',type='skybox',builtin='gradient',rgb1='.16 .23 .31',rgb2='.44 .55 .67',width='128',height='768')
    ET.SubElement(assets,'texture',name='tiles',type='2d',builtin='checker',mark='edge',
                  rgb1='.27 .33 .39',rgb2='.28 .34 .40',markrgb='.22 .28 .34',width='256',height='256')
    ET.SubElement(assets,'material',name='floor',texture='tiles',texrepeat='1 1',texuniform='true',reflectance='0')
    ET.SubElement(world,'geom',name='floor',type='plane',size='0 0 .1',material='floor',friction='1 .005 .0001')
    ET.SubElement(world,'light',pos='1 -1 3',dir='-.3 .3 -1',directional='true',diffuse='.68 .68 .68',specular='.18 .18 .18')
    ET.SubElement(world,'light',pos='-1 1 2',dir='.3 -.3 -.7',directional='true',castshadow='false',diffuse='.32 .36 .4')
    # Support stand and open waste basket. The rim has no invisible lid.
    x,y,z = BALL
    top = z-R
    geom(world,'cylinder',(x,y,top-.018),(.128 if multi else .115,.018),'.68 .43 .23 1',name='stool')
    geom(world,'cylinder',(x,y,.018),(.112,.018),DARK)
    geom(world,'cylinder',(x,y,top/2-.005),(.037,top/2-.03),STEEL)
    bx,by,bz = BIN
    ET.SubElement(world,'camera',name='bin',pos=vec([bx+.025,by+.045,bz+.19]),xyaxes='0 1 0 -1 0 0',fovy='57')
    geom(world,'cylinder',(bx,by,.014),(INNER+.012,.014),DARK,name='bin_bottom')
    for i,ang in enumerate(np.arange(32)*np.pi/16):
        x,y = np.array([bx,by])+(INNER+.006)*np.array([np.cos(ang),np.sin(ang)])
        rot = vec([0,0,ang])
        geom(world,'box',(x,y,bz/2),(.006,.0132,bz/2),'.045 .26 .29 1',euler=rot,name=f'wall_{i}')
        geom(world,'box',(x,y,bz-.015),(.009,.0137,.016),MINT,True,euler=rot)
        geom(world,'box',(x,y,.045),(.007,.0137,.012),DARK,True,euler=rot)
    paper(scene,world)
    if multi:
        # Equal mass, contact material and outline. Only the rendered color differs.
        from copy import deepcopy
        red = deepcopy(world.find("body[@name='paper']"))
        red.set('name','red')
        red.find('freejoint').set('name','red_free')
        red.find("geom[@name='ball']").set('name','ball_red')
        red.find("geom[@mesh='crumple']").set('rgba','.94 .055 .072 1')
        world.append(red)


def build(multi=False):
    scene = robot()
    ET.SubElement(scene,'option',timestep='.002',integrator='implicitfast',cone='elliptic',impratio='5')
    vis = ET.SubElement(scene,'visual')
    ET.SubElement(vis,'global',offwidth='1280',offheight='960')
    ET.SubElement(vis,'quality',shadowsize='1536',offsamples='2')
    ET.SubElement(vis,'map',znear='.007',zfar='18')
    ET.SubElement(vis,'headlight',ambient='.31 .31 .32',diffuse='.30 .30 .30',specular='.08 .08 .08')
    world = scene.find('worldbody')
    grippers(world,scene.find('actuator'))
    room(scene,world,multi)
    return mj.MjModel.from_xml_string(ET.tostring(scene,encoding='unicode'))


def paper_start(seed=None):
    """Sample by area over a 68 mm disk on the fixed support."""
    if seed is None:
        return BALL.copy()
    if type(seed) is not int or not 0 <= seed < 2**32:
        raise ValueError('seed must be an unsigned 32-bit integer')
    rng = np.random.default_rng(seed)
    radius = .068*np.sqrt(rng.random())
    angle = rng.uniform(-np.pi, np.pi)
    return BALL + radius*np.array([np.cos(angle), np.sin(angle), 0.])


def layout(seed):
    """Two identical-height paper balls on one stand, with counterbalanced colors."""
    rng = np.random.default_rng(seed // 2)
    positions = np.array([[.406, .215, .875], [.406, .073, .875]])
    positions[:, :2] += rng.uniform([-.008, -.004], [.008,.004], (2,2))
    return positions if seed % 2 == 0 else positions[::-1]


def reset(m,d,seed=None):
    start = paper_start(seed)
    mj.mj_resetData(m,d)
    d.joint("paper_free").qpos[:3] = start
    if m.nq == 54:
        white, red = layout(0 if seed is None else seed)
        d.joint('paper_free').qpos[:3] = white
        d.joint('red_free').qpos[:3] = red
    d.qpos[m.jnt_qposadr[m.actuator_trnid[:,0]]] = np.r_[HOME,[.061]*4]
    mj.mj_forward(m,d)
    feet = (m.geom_type==mj.mjtGeom.mjGEOM_SPHERE) & (m.geom_size[:,0]==.005)
    d.qpos[2] += .005 - min(d.geom_xpos[feet,2])
    mj.mj_forward(m,d)
