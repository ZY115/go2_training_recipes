import warp as wp

@wp.func
def transmitted(cmd: float, velocity: float, joint: int, speed_scale: float, derate: float, gain: float):
    knee = joint % 3 == 2
    stall = wp.where(knee, 35.55, 23.7)
    no_load = wp.where(knee, 20.07, 30.1)
    bound = wp.where(cmd * velocity > 0., stall * wp.max(0., 1. - wp.abs(velocity) / (no_load * speed_scale)), stall)
    torque = wp.clamp(cmd * gain, -bound, bound)
    return torque * (1. - derate * wp.min(wp.abs(torque), 20.) / 20.)
