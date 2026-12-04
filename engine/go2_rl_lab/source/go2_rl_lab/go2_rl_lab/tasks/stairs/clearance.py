import numpy as np
import torch
import warp as wp
from isaaclab.utils.math import quat_apply
from go2_rl_lab.tasks.mixed.terrain_mesh import MixedTerrainImporter


@wp.kernel
def closest_surface(mesh: wp.uint64, centers: wp.array(dtype=wp.vec3), output: wp.array(dtype=float)):
    i = wp.tid()
    p = centers[i]
    query = wp.mesh_query_point_sign_normal(mesh, p, 1.0, 1.0e-3)
    distance = float(1.0)
    if query.result:
        nearest = wp.mesh_eval_position(mesh, query.face, query.u, query.v)
        distance = query.sign * wp.length(p - nearest)
    output[i] = distance - 0.05


class ClearanceTerrainImporter(MixedTerrainImporter):
    def import_mesh(self, name, mesh):
        super().import_mesh(name, mesh)
        if name == 'terrain':
            self.radar_mesh = wp.Mesh(
                points=wp.array(np.asarray(mesh.vertices, dtype=np.float32), dtype=wp.vec3, device=self.device),
                indices=wp.array(np.asarray(mesh.faces, dtype=np.int32).ravel(), dtype=wp.int32, device=self.device))


def surface_clearance(env):

    robot = env.scene['robot']
    offset = torch.tensor([.293, 0., -.06], device=env.device).expand(env.num_envs, -1)
    centers = (robot.data.root_pos_w.torch + quat_apply(robot.data.root_quat_w.torch, offset)).contiguous()
    if not hasattr(env, '_radar_surface_distance'):
        env._radar_surface_distance = torch.empty(env.num_envs, device=env.device)
    output = env._radar_surface_distance

    stream = wp.stream_from_torch(torch.cuda.current_stream(env.device)) if str(env.device).startswith('cuda') else None
    wp.launch(closest_surface, dim=env.num_envs,
              inputs=[env.scene.terrain.radar_mesh.id, wp.from_torch(centers, dtype=wp.vec3), wp.from_torch(output)],
              device=env.device, stream=stream)
    return output


def radar_surface_penalty(env, margin=.05):
    clearance = surface_clearance(env)

    return torch.clamp((margin-clearance)/margin, min=0., max=3.).square()


def excessive_roll(env, limit_deg=8., scale_deg=8.):


    gravity = env.scene['robot'].data.projected_gravity_b.torch
    roll = torch.atan2(gravity[:, 1], -gravity[:, 2]).abs()
    excess = (roll - np.deg2rad(limit_deg)) / np.deg2rad(scale_deg)
    return torch.clamp(excess, min=0., max=3.).square()


def hold_support_gate(env, raw_gate, hold_s):

    if hold_s <= 0:
        return raw_gate
    if not hasattr(env, '_support_hold_remaining'):
        env._support_hold_remaining = torch.zeros_like(raw_gate, dtype=torch.float32)
        env._support_hold_step = None
    step = int(env.common_step_counter)
    if env._support_hold_step != step:
        remaining = env._support_hold_remaining
        remaining = torch.where(env.episode_length_buf <= 1, torch.zeros_like(remaining), remaining)
        remaining = torch.clamp(remaining-env.step_dt, min=0.)
        env._support_hold_remaining = torch.where(raw_gate, torch.full_like(remaining, hold_s), remaining)
        env._support_hold_step = step
    return raw_gate | (env._support_hold_remaining > 1.e-6)


def support_speed_tracking(env, std, command_name, asset_cfg, sensor_cfg,
                           support_rise=.08, force_threshold=10., minimum_speed=.3):


    robot = env.scene[asset_cfg.name]
    command = env.command_manager.get_command(command_name)[:, :2]
    velocity = robot.data.root_lin_vel_b.torch[:, :2]
    target = command.clone()
    if getattr(env.cfg, 'reactive_speed_tracking', False):
        z = robot.data.body_pos_w.torch[:, asset_cfg.body_ids, 2]
        forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w.torch[:, sensor_cfg.body_ids]
        loaded = torch.linalg.vector_norm(forces, dim=-1) > force_threshold
        front = torch.where(loaded[:, :2], z[:, :2], -torch.inf).amax(dim=1)
        rear = torch.where(loaded[:, 2:], z[:, 2:], torch.inf).amin(dim=1)
        ascending_support = loaded[:, :2].any(dim=1) & loaded[:, 2:].any(dim=1) & (front-rear > support_rise)
        ascending_support = hold_support_gate(env, ascending_support, getattr(env.cfg, 'reactive_tracking_hold_s', 0.))
        gate = ascending_support & (command[:, 0] > minimum_speed)
        allowed = torch.minimum(torch.clamp(velocity[:, 0], min=minimum_speed), command[:, 0])
        mode = getattr(env.cfg, 'reactive_tracking_mode', 'interval')
        if mode == 'target':
            allowed = torch.minimum(torch.full_like(command[:, 0], minimum_speed), command[:, 0])
        elif mode != 'interval':
            raise ValueError(f'Unknown reactive tracking mode: {mode}')
        target[:, 0] = torch.where(gate, allowed, command[:, 0])
    error = (target-velocity).square().sum(dim=1)
    return torch.exp(-error/std**2)


def level_ground_nose_down(env, limit_deg=3., flatness=.025):


    from isaaclab.utils.math import quat_apply_inverse, yaw_quat
    robot = env.scene['robot']
    hits = env.scene.sensors['height_scanner'].data.ray_hits_w.torch
    delta = hits - robot.data.root_pos_w.torch[:, None, :]
    heading = yaw_quat(robot.data.root_quat_w.torch)[:, None, :].expand(-1, hits.shape[1], -1)
    local = quat_apply_inverse(heading.reshape(-1, 4), delta.reshape(-1, 3)).reshape_as(delta)
    selected = torch.isfinite(hits).all(dim=-1) & (local[:, :, 0].abs() <= .25) & (local[:, :, 1].abs() <= .15)
    highest = torch.where(selected, hits[:, :, 2], -torch.inf).amax(dim=1)
    lowest = torch.where(selected, hits[:, :, 2], torch.inf).amin(dim=1)
    level = (selected.sum(dim=1) >= 6) & ((highest-lowest) <= flatness)

    gx = robot.data.projected_gravity_b.torch[:, 0]
    limit = np.sin(np.deg2rad(limit_deg))
    excess = torch.clamp((gx-limit)/np.sin(np.deg2rad(5.)), min=0., max=3.)
    return torch.where(level, excess.square(), torch.zeros_like(excess))
