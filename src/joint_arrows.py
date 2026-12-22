"""Camera-relative, read-only joint glyphs for the GLFW operator view."""
import numpy as np
from PIL import Image, ImageDraw
import mujoco as mj

INK=(9,24,39,255)
MOVING=(54,255,202,255)
REST=(194,210,225,255)
# Clockwise in screen coordinates. Try the anchor before looking for a free spot.
_offsets=np.arange(8)*np.pi/4
_ring=np.column_stack((np.sin(_offsets),-np.cos(_offsets)))
OFFSETS=np.vstack(([0,0],*[r*_ring for r in (14,26,38,52)]))


def arrow_path(center,axis_xy,facing,slide,negative):
    """Hinge: front arc of a right-handed rotation. Slider: projected travel."""
    length=np.linalg.norm(axis_xy)
    if length<1e-6 and slide:
        return None
    axis=axis_xy/length if length>=1e-6 else np.array([0.,-1.])
    if slide:
        points=np.array([-12.,12.])[:,None]*axis
    else:
        tangent=np.array([-axis[1],axis[0]])
        # Near edge-on, keep the front half of the ellipse legible.
        bend=np.copysign(max(.36,abs(facing)),facing)
        a=np.linspace(-1.53,1.53,25)[:,None]
        points=12*(np.sin(a)*tangent-np.cos(a)*bend*axis)
    return center+(points[::-1] if negative else points)


def layout(p,lab,drives,first,stop):
    occupied=[]
    for i in range(first,stop):
        jid=lab.m.actuator_trnid[i,0]
        slide=lab.m.jnt_type[jid]==mj.mjtJoint.mjJNT_SLIDE
        # The slide anchor is inside the wrist. Mark the actual moving finger pad.
        pos=lab.d.geom(lab.m.joint(jid).name).xpos if slide else lab.d.xanchor[jid]
        xy,_=p.project(pos)
        if xy is None or not (p.x<=xy[0]<p.x+p.w and p.y<=xy[1]<p.y+p.h):
            continue
        axis=lab.d.xaxis[jid]
        view=p.eye-pos
        facing=np.dot(axis,view)/np.linalg.norm(view)
        # Differential of the perspective projection, including off-centre rays.
        direction=np.array([axis@p.right,-axis@p.up])-(xy-p.center)*(axis@p.front)/p.focal
        options=xy+OFFSETS
        valid=np.all((options>=[p.x+18,p.y+18]) & (options<=[p.x+p.w-18,p.y+p.h-18]),axis=1)
        if occupied:
            valid &= np.all(np.sum((options[:,None]-occupied)**2,axis=2)>=29**2,axis=1)
        if not valid.any():
            continue
        center=options[valid][0]
        active=drives.active[i]
        points=arrow_path(center,direction,facing,slide,active and drives.delta[i]<0)
        if points is not None:
            occupied.append(center)
            yield xy,center,points,active


def render_arrows(markers,frame_height):
    """Rasterize small transparent glyphs without reading or changing camera images."""
    from OpenGL import GL as gl
    if not markers:
        return
    scale=3
    gl.glPushAttrib(gl.GL_ALL_ATTRIB_BITS)
    gl.glPushClientAttrib(gl.GL_CLIENT_PIXEL_STORE_BIT)
    try:
        gl.glDisable(gl.GL_DEPTH_TEST)
        gl.glEnable(gl.GL_BLEND)
        gl.glBlendFunc(gl.GL_SRC_ALPHA,gl.GL_ONE_MINUS_SRC_ALPHA)
        gl.glPixelStorei(gl.GL_UNPACK_ALIGNMENT,1)
        gl.glPixelStorei(gl.GL_UNPACK_ROW_LENGTH,0)
        gl.glPixelZoom(1,1)
        for anchor,center,path,active in markers:
            origin=np.floor(np.minimum(anchor-2,center-18)).astype(int)
            w,h=np.ceil(np.maximum(anchor+2,center+18)-origin).astype(int)
            tile=Image.new('RGBA',(w*scale,h*scale))
            draw=ImageDraw.Draw(tile)
            def points(coords):
                return [tuple(t) for t in np.rint((np.asarray(coords)-origin)*scale).astype(int)]
            if np.linalg.norm(center-anchor)>5:
                line=points([anchor,center])
                draw.line(line,INK,3*scale)
                draw.line(line,REST,scale)
            tip=path[-1]
            direction=tip-path[-2]
            direction/=np.linalg.norm(direction)
            side=np.array([-direction[1],direction[0]])
            for color,border in ((INK,1.5),(MOVING if active else REST,0)):
                stem=points(path)
                if len(path)==2:
                    stem=points([path[0],tip-direction*4])
                else:
                    stem=stem[:-2]
                draw.line(stem,color,int((3+2*border)*scale),joint='curve')
                base=tip-direction*(7+border)
                wing=side*(5+border*1.6)
                draw.polygon(points([tip+direction*border*1.7,base-wing,base+wing]),color)
            buf=np.ascontiguousarray(np.asarray(tile.resize((w,h),Image.Resampling.LANCZOS))[::-1])
            gl.glWindowPos2i(int(origin[0]),int(frame_height-origin[1]-h))
            gl.glDrawPixels(int(w),int(h),gl.GL_RGBA,gl.GL_UNSIGNED_BYTE,buf)
    finally:
        gl.glPopClientAttrib()
        gl.glPopAttrib()
