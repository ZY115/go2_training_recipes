import warp as wp
@wp.kernel(enable_backward=False)
def patch_stop_radar_margin(count:wp.array(dtype=wp.int32),geoms:wp.array(dtype=wp.vec2i),world:wp.array(dtype=wp.int32),bodies:wp.array(dtype=wp.int32),radar:wp.array(dtype=wp.int32),active:wp.array(dtype=wp.int32),enabled:int,margin:wp.array(dtype=float)):
    i=wp.tid()
    if i>=count[0]:return
    a=geoms[i][0];b=geoms[i][1];w=world[i]
    if enabled==1 and w>=0 and active[w]==1:
        if (radar[a]==1 and bodies[b]==0) or (radar[b]==1 and bodies[a]==0):
            margin[i]=0.002
