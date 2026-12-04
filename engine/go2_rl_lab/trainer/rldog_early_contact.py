import numpy as np
import torch
import warp as wp
from mujoco_warp._src.support import contact_force_fn
from mujoco_warp._src.types import vec5
from go2_rl_lab.utils.terrains import get_assigned_terrain_masks

@wp.kernel(enable_backward=False)
def detect_contacts(count:wp.array(dtype=wp.int32),geom:wp.array(dtype=wp.vec2i),world:wp.array(dtype=wp.int32),
 pos:wp.array(dtype=wp.vec3),frame:wp.array(dtype=wp.mat33),dist:wp.array(dtype=float),
 friction:wp.array(dtype=vec5),dims:wp.array(dtype=wp.int32),address:wp.array2d(dtype=wp.int32),force:wp.array2d(dtype=float),
 njmax:int,cone:int,bodies:wp.array(dtype=wp.int32),front:wp.array(dtype=wp.int32),origins:wp.array(dtype=wp.vec3),
 eligible:wp.array(dtype=wp.int32),raw:wp.array(dtype=wp.int32)):
    i=wp.tid()
    if i>=count[0]:return
    w=world[i]
    if w<0:return
    if eligible[w]==0:return
    a=geom[i][0];b=geom[i][1]
    if a<0 or b<0:return
    ta=bodies[a]==0;tb=bodies[b]==0
    if not ((front[a]==1 and tb) or (front[b]==1 and ta)):return
    f=contact_force_fn(cone,frame,friction,dims,address,force,njmax,count,w,i,False)
    if f[0]<=1.0:return
    normal=wp.vec3(frame[i][0,0],frame[i][0,1],frame[i][0,2])
    if wp.abs(normal[1])>=0.2:return
    sign=wp.float64(1.0)
    if ta:sign=wp.float64(-1.0)
    offset=sign*wp.float64(dist[i])*wp.float64(0.5)
    px=wp.float64(pos[i][0])+wp.float64(normal[0])*offset
    pz=wp.float64(pos[i][2])+wp.float64(normal[2])*offset
    if px<wp.float64(origins[w][0])+wp.float64(0.75)-wp.float64(0.0001):return
    if pz<=wp.float64(origins[w][2])+wp.float64(0.01):return
    wp.atomic_max(raw,w,1)


def install(e):
    if hasattr(e,'_early_contact_probe'):return e._early_contact_probe
    solver=e.sim.physics_manager._solver;bodies=solver.mjw_model.geom_bodyid.numpy();mj=solver.mj_model
    front=np.array([int('FL_' in (mj.body(int(b)).name or '') or 'FR_' in (mj.body(int(b)).name or '')) for b in bodies],dtype=np.int32)
    assert front.sum()>0
    class Probe:pass
    probe=Probe();probe.raw=torch.zeros(e.num_envs,dtype=torch.int32,device=e.device);probe.latched=torch.zeros_like(probe.raw,dtype=torch.bool)
    probe.eligible=torch.zeros_like(probe.raw);probe.legacy=torch.zeros_like(probe.latched);probe.reset_calls=0;probe.reset_envs=0;probe.ticks=0
    flags=wp.array(front,dtype=wp.int32,device=e.device)
    original_update=e.scene.update;original_reset=e._reset_idx
    def reset(ids):
        original_reset(ids)
        probe.raw[ids]=0;probe.latched[ids]=False;probe.legacy[ids]=False
        probe.reset_calls+=1;probe.reset_envs+=probe.raw[ids].numel()
    def update(dt):
        original_update(dt);probe.ticks+=1
        valid=e.episode_length_buf>1
        probe.eligible.copy_((get_assigned_terrain_masks(e)['stair_flight_up']&valid).to(torch.int32))
        probe.raw.zero_();d=solver.mjw_data
        wp.launch(detect_contacts,dim=d.naconmax,inputs=[d.nacon,d.contact.geom,d.contact.worldid,d.contact.pos,d.contact.frame,d.contact.dist,
          d.contact.friction,d.contact.dim,d.contact.efc_address,d.efc.force,d.njmax,solver.mjw_model.opt.cone,
          solver.mjw_model.geom_bodyid,flags,wp.from_torch(e.scene.env_origins,dtype=wp.vec3),wp.from_torch(probe.eligible),wp.from_torch(probe.raw)],device=e.device)
        probe.latched.logical_and_(valid);probe.latched.logical_or_(probe.raw.bool())
    e.scene.update=update;e._reset_idx=reset;e._early_contact_probe=probe
    print('[EARLY_CONTACT_INSTALLED] actual_solver_force_gt1N=True terrain_surface_point=True nonwall=True physics_200Hz=True actor_inputs_added=0',flush=True)
    return probe
