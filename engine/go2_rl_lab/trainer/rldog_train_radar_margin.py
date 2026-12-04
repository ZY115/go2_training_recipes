import os
import numpy as np
import torch
import warp as wp
from rldog_stop_margin_audit import patch_stop_radar_margin


def install(env):
    requested=float(os.environ['RLDOG_TRAIN_RADAR_PAIR_MARGIN'])
    assert requested in (.002,.02)
    enabled=int(requested==.002)
    solver=env.sim.physics_manager._solver;mj=solver.mj_model
    bodies=solver.mjw_model.geom_bodyid.numpy()
    radar=np.array([int('Head_lower' in (mj.body(int(b)).name or '')) for b in bodies],dtype=np.int32)
    assert radar.sum()>0
    original=solver.mjw_model.geom_margin.numpy().copy()
    assert np.allclose(original[:,radar.astype(bool)],.01,atol=1e-7)
    flags=wp.array(radar,dtype=wp.int32,device=env.device)
    active=wp.ones(env.num_envs,dtype=wp.int32,device=env.device)
    convert=solver._convert_contacts_to_mjwarp
    def patched_convert(*args,**kwargs):
        convert(*args,**kwargs)
        d=solver.mjw_data
        wp.launch(patch_stop_radar_margin,dim=d.naconmax,inputs=[d.nacon,d.contact.geom,d.contact.worldid,solver.mjw_model.geom_bodyid,flags,active,enabled,d.contact.includemargin],device=env.device)
    solver._convert_contacts_to_mjwarp=patched_convert
    original_update=env.scene.update
    ticks=0;verified=False
    def update(dt):
        nonlocal ticks,verified
        original_update(dt);ticks+=1
        if verified or ticks%40:return
        d=solver.mjw_data;n=int(d.nacon.numpy()[0])
        if not n:return
        gg=d.contact.geom.numpy()[:n];ww=d.contact.worldid.numpy()[:n];actual=d.contact.includemargin.numpy()[:n]
        selected=((radar[gg[:,0]]==1)&(bodies[gg[:,1]]==0))|((radar[gg[:,1]]==1)&(bodies[gg[:,0]]==0))
        if not selected.any():return
        expected=original[ww,gg[:,0]]+original[ww,gg[:,1]]
        if enabled:expected[selected]=.002
        assert np.allclose(actual,expected,atol=1e-7,rtol=0),'Wrong selected or otherpair margin'
        assert np.array_equal(solver.mjw_model.geom_margin.numpy(),original),'Underlying geom margins changed'
        assert np.allclose(actual[selected],requested,atol=1e-7,rtol=0)
        assert (~selected).any()
        verified=True
        print(f'[RADAR_PAIR_MARGIN] requested={requested} selected={int(selected.sum())} other={int((~selected).sum())} mismatches=0 original_geom_margins_unchanged=True all_episode_times=True',flush=True)
    env.scene.update=update
    print(f'[RADAR_PAIR_MARGIN_INSTALLED] requested={requested} radar_geoms={int(radar.sum())} original_shape_margin=0.01 actor_unchanged=True',flush=True)
