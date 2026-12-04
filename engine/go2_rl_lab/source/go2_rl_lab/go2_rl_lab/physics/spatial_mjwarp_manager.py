import warp as wp
from go2_rl_lab.physics.resettable_mjwarp_manager import NewtonMJWarpResettableManager

@wp.kernel(enable_backward=False)
def apply_spatial_mu(count:wp.array(dtype=wp.int32),s0:wp.array(dtype=wp.int32),s1:wp.array(dtype=wp.int32),
                     p0:wp.array(dtype=wp.vec3),p1:wp.array(dtype=wp.vec3),
                     bodies:wp.array(dtype=wp.int32),worlds:wp.array(dtype=wp.int32),base_mu:wp.array(dtype=float),
                     enabled:wp.array(dtype=wp.int32),split_x:wp.array(dtype=float),
                     floor_mu:wp.array(dtype=float),stair_mu:wp.array(dtype=float),scale:wp.array(dtype=float)):
    i=wp.tid()
    if i>=count[0]:return
    scale[i]=1.0
    a=s0[i];b=s1[i]
    if a<0 or b<0:return
    ba=bodies[a];bb=bodies[b]
    world=int(-1);point=wp.vec3(0.0)
    if ba<0 and bb>=0:
        world=worlds[b];point=p0[i]
    elif bb<0 and ba>=0:
        world=worlds[a];point=p1[i]
    if world<0:return
    if enabled[world]==0:return
    mu=floor_mu[world]
    if point[0]>=split_x[world]-0.0001:mu=stair_mu[world]
    combined=wp.max(base_mu[a],base_mu[b])
    if combined>0.000001:scale[i]=mu/combined

class NewtonSpatialMJWarpManager(NewtonMJWarpResettableManager):
    @classmethod
    def _build_solver(cls,model,solver_cfg):
        if solver_cfg.use_mujoco_contacts:
            raise ValueError("Spatial friction requires Newton-generated contacts")
        super()._build_solver(model,solver_cfg)
        cls.spatial_enabled=wp.zeros(model.world_count,dtype=wp.int32,device=model.device)
        cls.spatial_split=wp.zeros(model.world_count,dtype=float,device=model.device)
        cls.spatial_floor=wp.ones(model.world_count,dtype=float,device=model.device)
        cls.spatial_stair=wp.ones(model.world_count,dtype=float,device=model.device)
    @classmethod
    def _initialize_contacts(cls):
        super()._initialize_contacts()
        c=cls._contacts
        if c is not None and c.rigid_contact_stiffness is None:
            c.per_contact_shape_properties=True
            c.rigid_contact_stiffness=wp.zeros(c.rigid_contact_max,dtype=float,device=cls.backend.model.device)
            c.rigid_contact_damping=wp.zeros_like(c.rigid_contact_stiffness)
            c.rigid_contact_friction=wp.ones_like(c.rigid_contact_stiffness)
    @classmethod
    def _step_solver(cls,state_0,state_1,control,contacts,substep_dt):
        if contacts is not None:
            m=cls.backend.model;c=contacts
            wp.launch(apply_spatial_mu,dim=c.rigid_contact_max,inputs=[c.rigid_contact_count,
                c.rigid_contact_shape0,c.rigid_contact_shape1,c.rigid_contact_point0,c.rigid_contact_point1,
                m.shape_body,m.shape_world,m.shape_material_mu,cls.spatial_enabled,cls.spatial_split,
                cls.spatial_floor,cls.spatial_stair,c.rigid_contact_friction],device=m.device)

            cls._solver._invalidate_contact_fast_path()
        super()._step_solver(state_0,state_1,control,contacts,substep_dt)

    @classmethod
    def _solver_specific_clear(cls):
        cls.spatial_enabled=cls.spatial_split=cls.spatial_floor=cls.spatial_stair=None
        super()._solver_specific_clear()
