"""Calibrated RGB observations and a deterministic, scene-specific paper detector."""
from dataclasses import dataclass
import numpy as np
from scipy import ndimage


class DetectionError(ValueError):
    """The policy abstains instead of substituting a known target."""


@dataclass(frozen=True)
class Calibration:
    xyz: list
    rotation: list
    fovy_deg: float

    def intersect(self, uv, shape, z):
        h, w = shape[:2]
        f = h / (2 * np.tan(np.deg2rad(self.fovy_deg) / 2))
        # MuJoCo cameras look down local -Z, with local +Y up.
        ray = np.asarray(self.rotation) @ [(uv[0]+.5-w/2)/f, (h/2-uv[1]-.5)/f, -1.]
        if ray[2] >= -1e-6 or self.xyz[2] <= z:
            raise DetectionError('ray misses support plane')
        return np.array(self.xyz) + ray * ((z - self.xyz[2]) / ray[2])


def calibrate(lab, name='head'):
    """Only the sensor pose and RGB image cross the perception boundary."""
    cam = lab.d.camera(name)
    return Calibration(cam.xpos.tolist(), cam.xmat.reshape(3, 3).tolist(),
                              float(lab.m.camera(name).fovy[0]))


def capture(lab, renderer, name='head'):
    calibration = calibrate(lab, name)
    renderer.update_scene(lab.d, camera=name)
    return renderer.render(), calibration


def locate(rgb, calibration, center_z=.875):
    """Return paper position, pixel center and mask area. No depth or scene IDs."""
    r, g, b = np.moveaxis(rgb.astype(np.int16), -1, 0)
    # Warm near-neutral facets above the wooden stand. Ignore cool robot shells.
    white = (r >= 112) & (r >= b) & (r-b < 52) & (g >= b-3) & (r-g < 32)
    labels, count = ndimage.label(white)
    candidates = []
    for i, rect in enumerate(ndimage.find_objects(labels, count), 1):
        rows, cols = rect
        h, w = rows.stop-rows.start, cols.stop-cols.start
        if min(w, h) < 15 or max(w, h) > 68 or min(w, h)/max(w, h) < .67:
            continue
        area = int((labels[rect] == i).sum())
        if area < .44*w*h:
            continue
        uv = [(cols.start+cols.stop-1)/2, (rows.start+rows.stop-1)/2]
        try:
            pos = calibration.intersect(uv, rgb.shape, center_z)
        except DetectionError:
            continue
        if .23 < pos[0] < .54 and -.02 < pos[1] < .30:
            candidates.append((pos, uv, area))
    if len(candidates) != 1:
        raise DetectionError(f'expected one paper candidate, found {len(candidates)}')
    return candidates[0]
