import numpy as np
import warp as wp

TOP=(27.5,45.)
LINE=(37.3,56.)
W0=(42.,28.)
BRAKE=(30.,56.)
CAP=(27.5,45.)
SOFT=.9
KNEE_LIMIT=-2.7227


@wp.func
def transmitted_1202(cmd: float, velocity: float, joint: int, speed_scale: float, derate: float, gain: float):

    knee = joint % 3 == 2
    top = wp.where(knee, 45., 27.5)
    line = wp.where(knee, 56., 37.3)
    no_load = wp.where(knee, 28., 42.)
    brake = wp.where(knee, 56., 30.)
    bound = wp.where(cmd * velocity > 0., wp.min(top, line * wp.max(0., 1. - wp.abs(velocity) / (no_load * speed_scale))), brake)
    torque = wp.clamp(cmd * gain, -bound, bound)
    return torque * (1. - derate * wp.min(wp.abs(torque), 20.) / 20.)


@wp.func
def limit_1202(request: float, velocity: float, joint: int, scale: float):

    knee = joint % 3 == 2
    cap = wp.where(knee, 45., 27.5)
    line = wp.where(knee, 56., 37.3)
    no_load = wp.where(knee, 28., 42.)
    return scale * wp.where(request * velocity > 0., wp.min(cap, .9 * line * wp.max(0., 1. - wp.abs(velocity) / no_load)), cap)


def transmitted_np(cmd, velocity, speed_scale=1., derate=0., gain=1.):

    cmd = np.asarray(cmd, float); velocity = np.asarray(velocity, float); knee = (np.arange(cmd.shape[-1]) % 3 == 2).astype(int)
    top, line, no_load, brake = (np.asarray(v)[knee] for v in (TOP, LINE, W0, BRAKE))
    bound = np.where(cmd * velocity > 0., np.minimum(top, line * np.maximum(0., 1. - np.abs(velocity) / (no_load * speed_scale))), brake)
    torque = np.clip(cmd * gain, -bound, bound)
    return torque * (1. - derate * np.minimum(np.abs(torque), 20.) / 20.)


def limit_np(request, velocity, scale=1.):
    request = np.asarray(request, float); velocity = np.asarray(velocity, float); knee = (np.arange(request.shape[-1]) % 3 == 2).astype(int)
    cap, line, no_load = (np.asarray(v)[knee] for v in (CAP, LINE, W0))
    return scale * np.where(request * velocity > 0., np.minimum(cap, SOFT * line * np.maximum(0., 1. - np.abs(velocity) / no_load)), cap)
