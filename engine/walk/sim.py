from pathlib import Path
import numpy as np
import mujoco,json
import ev
cfg=json.loads(Path(__file__).with_name("sim_config.json").read_text())
default=np.array(cfg["default_angles"])
models={}
actor=None
def trial(kind, axis, command, seed, mu, steps=12, playback=None, approach=.5, hold_x=1.65, sensor=None, observe=None, post_step=None, stiffness_scale=None, support_torque=None):
    flat = kind == 'flat'
    down = kind in ('down','down_hold')
    key = (flat, down, steps, mu)
    if key not in models:
        m, _ = ev.scene(.185, .27, steps, 1.1, not flat, 1., down, mu, mu, mu, flat)
        ev.configure_mujoco(m, cfg)
        models[key] = m
    m = models[key]
    d = mujoco.MjData(m)
    qp, qv, act = ev.get_joint_indices(m, cfg['policy_joint_names'])
    rng = np.random.default_rng(seed)
    yaw = rng.uniform(-.0873,.0873)
    d.qpos[:3] = [.9-approach, rng.uniform(-.06,.06), .4 + (.185*steps if down else 0)]
    d.qpos[3:7] = [np.cos(yaw/2),0,0,np.sin(yaw/2)]
    d.qpos[qp] = default
    mujoco.mj_forward(m,d)
    base = m.body('base').id
    radar = m.geom('base_sphere1').id
    trunk = set(np.flatnonzero(m.geom_bodyid == base)) - {radar}
    surfaces = set(np.flatnonzero(m.geom_bodyid == 0))
    target = default.copy()
    history = None
    action = np.zeros(12)
    speed_samples = []
    hold_positions = []
    peak_torque = peak_up = peak_pitch = 0.
    radar_hit = body_hit = fallen = finished = False
    stop_start = None
    deadline = 9 if flat else 50
    if playback is not None:
        deadline = 2+playback[2]
    max_height = -float('inf')
    for tick in range(round(deadline/m.opt.timestep)):
        if tick == round(2/m.opt.timestep):
            radar_z_start = float(d.geom_xpos[radar,2])
        if sensor is not None:
            mujoco.mj_rnePostConstraint(m,d)
            specific = np.zeros(6)
            mujoco.mj_objectAcceleration(m,d,mujoco.mjtObj.mjOBJ_GEOM,radar,specific,1)
            sensor.append((float(d.time),float(d.qpos[0]),*specific[3:]))
        if tick % cfg['control_decimation'] == 0:
            cmd = np.zeros(3)
            if d.time >= 2:
                cmd[axis] = command
                if playback is not None:
                    index = max(0,np.searchsorted(playback[0],d.time-2,side='right')-1)
                    cmd = playback[1][index].copy()
                if kind in ('hold','down_hold') and stop_start is None and d.qpos[0] >= hold_x:
                    stop_start = d.time
                if stop_start is not None and d.time-stop_start < 5:
                    cmd[:] = 0
                    hold_positions.append(d.qpos[:3].copy())
            if observe is not None:
                observe(m,d,cmd)
            gravity = ev.get_gravity_orientation(d.qpos[3:7])
            terms = [d.qvel[3:6]*.25,gravity,cmd*[.5,1,1],d.qpos[qp]-default,d.qvel[qv]*.05,action]
            if history is None:
                history = [np.tile(term,(10,1)) for term in terms]
            else:
                for buf, term in zip(history,terms):
                    buf[:-1] = buf[1:]
                    buf[-1] = term
            obs = np.concatenate([buf.ravel() for buf in history]).astype(np.float32)[None]
            action = actor.run(['actions'],{'obs':obs})[0][0]
            target = default+.25*np.clip(action,-100,100)
            if flat and d.time >= 4:
                body_v = d.xmat[base].reshape(3,3).T @ d.qvel[:3]
                speed_samples.append(float(body_v[axis] if axis<2 else d.qvel[5]))
        torque = 25*(target-d.qpos[qp])-.5*d.qvel[qv]
        if stiffness_scale is not None:
            scale = stiffness_scale(d)
            if scale is not None:
                torque = 25*scale*(target-d.qpos[qp])-.5*d.qvel[qv]
        if support_torque is not None:
            extra = support_torque(m,d,qv)
            if extra is not None:
                torque = torque+extra
        d.ctrl[act] = ev.clip_torque_speed(torque,d.qvel[qv],cfg['motor'])
        mujoco.mj_step(m,d)
        if post_step is not None:
            post_step(m,d)
        if d.time < 2:
            continue
        pitch = np.rad2deg(np.arcsin(np.clip(ev.get_gravity_orientation(d.qpos[3:7])[0],-1,1)))
        max_height = max(max_height,float(d.qpos[2]))
        peak_up = max(peak_up,-pitch)
        peak_pitch = max(peak_pitch,abs(pitch))
        peak_torque = max(peak_torque, float(np.abs(d.qfrc_actuator[qv][2::3]).max()))
        radar_hit |= any((c.geom1==radar and c.geom2 in surfaces) or (c.geom2==radar and c.geom1 in surfaces) for c in d.contact)
        if not body_hit:
            body_hit = any((c.geom1 in trunk and c.geom2 in surfaces) or
                           (c.geom2 in trunk and c.geom1 in surfaces) for c in d.contact)
        if d.xmat[base,8] < np.cos(np.deg2rad(75)) or d.qpos[2]<.12:
            fallen = True
            break
        if not flat and d.qpos[0]>.9+.27*steps+.5 and abs(d.qpos[1])<.53 and d.qpos[2]>(.2 if down else steps*.185+.2):
            finished = True
            break
    drift = (np.linalg.norm(np.asarray(hold_positions)[:,:2]-hold_positions[0][:2],axis=1).max()
             if hold_positions else None)
    return dict(kind=kind,axis=axis,cmd=command,seed=seed,mu=mu,steps=steps,
                observed_mean=float(np.mean(speed_samples)) if speed_samples else None,
                finished=finished,fallen=fallen,radar_hit=bool(radar_hit),body_hit=body_hit,time_s=round(d.time,3),
                max_nose_up_deg=float(peak_up),max_abs_pitch_deg=float(peak_pitch),
                calf_peak_nm=peak_torque,final_x=float(d.qpos[0]),final_z=float(d.qpos[2]),radar_delta_z=float(d.geom_xpos[radar,2])-radar_z_start,max_z=max_height,approach=approach,hold_x=hold_x,
                hold_time_s=len(hold_positions)*.02,max_hold_xy_drift_m=drift)
