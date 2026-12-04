from pathlib import Path
import xml.etree.ElementTree as ET
import numpy as np
import mujoco
ROOT=Path(__file__).resolve().parents[1]/"go2_rl_lab"
def get_gravity_orientation(quaternion: np.ndarray) -> np.ndarray:

    qw, qx, qy, qz = quaternion
    return np.array(
        [
            2.0 * (-qz * qx + qw * qy),
            -2.0 * (qz * qy + qw * qx),
            1.0 - 2.0 * (qw * qw + qz * qz),
        ],
        dtype=np.float32,
    )


def clip_torque_speed(
    effort: np.ndarray,
    joint_velocity: np.ndarray,
    motor_cfg: dict,
) -> np.ndarray:

    if not motor_cfg["use_torque_speed_curve"]:
        return effort

    speed_x1 = float(motor_cfg["X1"])
    speed_x2 = float(motor_cfg["X2"])
    effort_y1 = float(motor_cfg["Y1"])
    effort_y2 = float(motor_cfg["Y2"])
    if speed_x2 <= speed_x1:
        raise ValueError("motor.X2 must be greater than motor.X1")

    same_direction = joint_velocity * effort > 0.0
    maximum_effort = np.where(same_direction, effort_y1, effort_y2)
    high_speed_effort = maximum_effort * (
        1.0 - (np.abs(joint_velocity) - speed_x1) / (speed_x2 - speed_x1)
    )
    maximum_effort = np.where(
        np.abs(joint_velocity) < speed_x1,
        maximum_effort,
        np.maximum(high_speed_effort, 0.0),
    )
    return np.clip(effort, -maximum_effort, maximum_effort)


def configure_mujoco(model: mujoco.MjModel, config: dict) -> None:

    model.opt.timestep = float(config["simulation_dt"])
    integrators = {
        "euler": mujoco.mjtIntegrator.mjINT_EULER,
        "rk4": mujoco.mjtIntegrator.mjINT_RK4,
        "implicit": mujoco.mjtIntegrator.mjINT_IMPLICIT,
        "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST,
    }
    solvers = {
        "cg": mujoco.mjtSolver.mjSOL_CG,
        "newton": mujoco.mjtSolver.mjSOL_NEWTON,
    }
    model.opt.integrator = integrators[config["integrator"].lower()]
    model.opt.solver = solvers[config["solver"].lower()]
    model.opt.iterations = int(config["solver_iterations"])
    if hasattr(model.opt, "ls_iterations"):
        model.opt.ls_iterations = int(config["line_search_iterations"])


def get_joint_indices(model: mujoco.MjModel, joint_names: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:

    joint_ids = []
    actuator_ids = []
    for joint_name in joint_names:
        joint_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, joint_name)
        if joint_id < 0:
            raise ValueError(f"Joint '{joint_name}' is missing from the MuJoCo model")
        joint_ids.append(joint_id)

        matching_actuators = np.flatnonzero(model.actuator_trnid[:, 0] == joint_id)
        if matching_actuators.size != 1:
            raise ValueError(f"Expected exactly one actuator for joint '{joint_name}'")
        actuator_ids.append(int(matching_actuators[0]))

    joint_ids_array = np.asarray(joint_ids, dtype=np.int32)
    return (
        model.jnt_qposadr[joint_ids_array],
        model.jnt_dofadr[joint_ids_array],
        np.asarray(actuator_ids, dtype=np.int32),
    )

def scene(rise, depth, steps, width, walls, mass, descending=False, friction=1., floor_friction=None, stair_friction=None, flat_ground=False):
    root = ET.parse(ROOT / 'deploy/deploy_mujoco/assets/go2.xml').getroot()
    root.find('compiler').set('meshdir', str(ROOT / 'deploy/deploy_mujoco/assets/go2'))
    base = root.find(".//body[@name='base']")
    radar = base.find("geom[@name='base_sphere1']")
    radar.set('size', '0.05')
    if mass:
        payload = ET.SubElement(base, 'body', name='payload', pos='0 0 .08')
        ET.SubElement(payload, 'inertial', pos='0 0 0', mass=str(mass), diaginertia='.002 .002 .002')
    world = root.find('worldbody')
    ET.SubElement(world, 'geom', name='floor', type='plane', size='0 0 0.1', friction='1 0.005 0.0001')
    x0 = 0.9
    for i in range(0 if flat_ground else steps):
        h = (steps-i-1)*rise if descending else (i+1)*rise
        if h == 0:
            continue
        ET.SubElement(world, 'geom', name=f'step_{i}', type='box',
                      pos=f'{x0 + (i + .5) * depth} 0 {h / 2}',
                      size=f'{depth/2} {width/2} {h/2}')
    top_x = x0 + steps * depth
    if flat_ground:
        pass
    elif descending:
        ET.SubElement(world, 'geom', name='landing', type='box',
                      pos=f'{(x0-3)/2} 0 {steps*rise/2}', size=f'{(x0+3)/2} {width/2} {steps*rise/2}')
    else:
        ET.SubElement(world, 'geom', name='landing', type='box',
                      pos=f'{top_x+1.5} 0 {steps*rise/2}', size=f'1.5 {width/2} {steps*rise/2}')
    if walls:
        for side in (-1, 1):
            ET.SubElement(world, 'geom', name=f'wall_{side}', type='box',
                          pos=f'{(top_x+3)/2} {side*(width/2+.05)} {steps*rise/2+.7}',
                          size=f'{(top_x+3)/2} .05 {steps*rise/2+.7}')
    model = mujoco.MjModel.from_xml_string(ET.tostring(root, encoding='unicode'))
    model.geom_friction[:,0] = friction
    if floor_friction is not None or stair_friction is not None:

        for i in range(model.ngeom):
            name = model.geom(i).name
            if name == 'floor' or name == 'landing' or name.startswith('step_'):
                model.geom_priority[i] = 1
                mu = floor_friction if name == 'floor' else stair_friction
                model.geom_friction[i,0] = friction if mu is None else mu
    return model, top_x
