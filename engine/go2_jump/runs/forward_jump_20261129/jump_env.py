import numpy as np
import torch
import warp as wp
import mujoco_warp as mw
import mujoco as mj
import json
import xml.etree.ElementTree as ET
from pathlib import Path
from physics import Sim, STANCE as FIELD, DT, PACK, ROOT
from guide_motor import transmitted
from drive_1202 import transmitted_1202,limit_1202,TOP as TOP_1202,BRAKE as BRAKE_1202,KNEE_LIMIT as KNEE_LIMIT_1202


STANCE = [s for s in FIELD if s['kind']=='预备站姿'] + json.loads(Path(__file__).with_name('real_ready_stances_1201.json').read_text())['stances']


STANCE_1202 = json.loads(Path(__file__).with_name('real_ready_stances_1202.json').read_text())['stances']
def use_stances_1202():
    if len(STANCE)==14:STANCE.extend(STANCE_1202)

STANCE_1203 = json.loads(Path(__file__).with_name('real_ready_stances_1203.json').read_text())['stances'] if Path(__file__).with_name('real_ready_stances_1203.json').exists() else []
def use_stances_1203():
    use_stances_1202()
    if len(STANCE)==19:STANCE.extend(STANCE_1203)


ALIGNED=[False];ALIGNED_PITCH=1.5
def use_stances_aligned(name='aligned_stances_1203.json'):
    if not ALIGNED[0]:
        STANCE[:]=json.loads(Path(__file__).with_name(name).read_text())['stances'];ALIGNED[0]=True


def use_stances_family():use_stances_aligned('posture_family.json')

NSTAT = 78


BOARD_DEPTH = .03
BOARD_FAR = .02
BOARD_NOMINAL = .10
FOOT_R = .022


BOARD_TOUCH = 0.
BOARD_TRUNK = 2.
EPA_HORIZON = 64
STAND_BONUS = 1.5
WEAK_SHARE = .125
GATE_SHARE = .25
GATE_MODELS = 64
LATERAL_LIMIT = .12
SETTLE_LIMIT = .15
SECOND_FLIGHT = .06
SETTLE_TIME = 1.
HOLD_FROM = .5
HOLD_DRIFT = 30.
SETTLE_STEPS = 150
STILL_UNTIL = 2.
PREPUSH_AIR = 60.
ACC_SUPPORT = 6.
FOOT_LIFT = 4.
FOOT_HEIGHT = 100.
HEIGHT_CAP = .15
STANCE_MOVE = 20.
MOVE_CAP = .10
SHORT_SHARE = .5


HEAD_FALL = 27.


ACC_AIR = (2.4, 2.3, 4.5)
ACC_AIR_SCALE = (0., 1.5)
ACC_GROUND = (0., .5)


TILT_FREE = .06
TILT_COST = 20.
TILT_BASE = 5.


@wp.kernel
def apply_motor(tick:wp.array(dtype=int),current:wp.array2d(dtype=float),ring:wp.array3d(dtype=float),q:wp.array2d(dtype=float),v:wp.array2d(dtype=float),pars:wp.array2d(dtype=float),mu:wp.array2d(dtype=float),offset:wp.array2d(dtype=float),scale:wp.array2d(dtype=float),ctrl:wp.array2d(dtype=float),dry:wp.array2d(dtype=float),cmd_out:wp.array2d(dtype=float),sat:wp.array2d(dtype=float),power:wp.array2d(dtype=float),peaks:wp.array3d(dtype=float),stats:wp.array2d(dtype=float),enabled:wp.array(dtype=int),drive:int,ff:wp.array2d(dtype=float),ffmode:wp.array2d(dtype=float),ffring:wp.array3d(dtype=float)):
    w,j=wp.tid();k=tick[0]
    ring[w,k%8,j]=current[w,j]
    target=ring[w,(k+8-int(pars[w,2]))%8,j]
    dq=v[w,6+j];req=60.*(target-q[w,7+j])-2.*dq


    held=1.0e9
    if ffmode[w,j]>.5 and q[w,7+j-j%3+2]<-1.25:
        held=ff[w,j]
        if ffmode[w,j]<1.5:held=ff[w,j]*limit_1202(1.,dq,j,.88)
    ffring[w,k%8,j]=held
    sent=ffring[w,(k+8-int(pars[w,2]))%8,j]
    if sent<5.0e8:req=sent
    knee=j%3==2;stall=wp.where(knee,35.55,23.7);w0=wp.where(knee,20.07,30.1)
    positive=req*dq>0.;cap=wp.where(knee,24.,20.)
    limit=.88*wp.where(positive,wp.min(cap,.9*stall*wp.max(0.,1.-wp.abs(dq)/w0)),cap)


    if drive==1:limit=limit_1202(req,dq,j,.88)
    cmd=wp.clamp(req,-limit,limit)
    motor=transmitted(cmd,dq,j,pars[w,1],pars[w,0],scale[w,j])
    if drive==1:motor=transmitted_1202(cmd,dq,j,pars[w,1],pars[w,0],scale[w,j])
    ctrl[w,j]=motor;dry[w,6+j]=offset[w,j]+mu[w,j]*wp.abs(motor)
    cmd_out[w,j]=cmd;sat[w,j]=float(wp.abs(req)>=.95*limit and wp.abs(req)>1.)
    power[w,j]=wp.max(0.,motor*dq)
    if enabled[0]==0 or stats[w,14]>0.:return
    peaks[w,j,0]=wp.max(peaks[w,j,0],wp.abs(dq))
    peaks[w,j,1]=wp.max(peaks[w,j,1],wp.abs(cmd))
    peaks[w,j,2]+=sat[w,j]*.002
    peaks[w,j,3]=wp.max(peaks[w,j,3],wp.abs(motor))
    peaks[w,j,4]=wp.max(peaks[w,j,4],wp.where(wp.abs(dq)>15. and positive,wp.abs(motor),0.))

@wp.kernel
def latch_overflow(bits:wp.array(dtype=int),latch:wp.array(dtype=int)):
    w=wp.tid();latch[w]=latch[w]|bits[w]

@wp.kernel
def contact_flags(n:wp.array(dtype=int),world:wp.array(dtype=int),geom:wp.array(dtype=wp.vec2i),dist:wp.array(dtype=float),lut:wp.array(dtype=int),floor:int,flags:wp.array2d(dtype=int),board:int,side:wp.array(dtype=int)):
    i=wp.tid()
    if i<n[0] and dist[i]<=0.0001:
        a=geom[i][0];b=geom[i][1]
        if a==floor or b==floor:
            g=wp.where(a==floor,b,a);wp.atomic_max(flags,world[i],lut[g],1)
        if board>=0 and (a==board or b==board):
            g=wp.where(a==board,b,a);wp.atomic_max(flags,world[i],6+side[g],1)

@wp.kernel
def score(phase:wp.array(dtype=int),s:wp.array2d(dtype=float),q:wp.array2d(dtype=float),v:wp.array2d(dtype=float),imu:wp.array2d(dtype=float),contact:wp.array2d(dtype=int),base_xy:wp.array2d(dtype=float),sat:wp.array2d(dtype=float),power:wp.array2d(dtype=float),enabled:wp.array(dtype=int),goal:wp.array(dtype=float),tick:wp.array(dtype=int),footids:wp.array(dtype=int),geom_pos:wp.array2d(dtype=wp.vec3),previous:wp.array2d(dtype=wp.vec3),lateral_limit:float,second_flight:float,settle_time:float,board_on:int,dist_weight:float):
    w=wp.tid()
    if w==0:tick[0]+=1
    sliding=float(0.);cx=float(0.);cy=float(0.);front=float(0.);hind=float(0.)
    for j in range(4):
        now=geom_pos[w,footids[j]];prev=previous[w,j]
        if contact[w,j]>0:
            sliding+=wp.length(wp.vec2(now[0]-prev[0],now[1]-prev[1]))
        previous[w,j]=now
        cx+=.25*now[0];cy+=.25*now[1]
        if j<2:front+=.5*now[0]
        else:hind+=.5*now[0]
    if enabled[0]==0 or s[w,14]>0.:return
    qw=q[w,3];qx=q[w,4];qy=q[w,5];qz=q[w,6]
    tilt=wp.acos(wp.clamp(1.-2.*(qx*qx+qy*qy),-1.,1.))
    pitch=wp.asin(wp.clamp(2.*(qw*qy-qz*qx),-1.,1.))
    acc=wp.length(wp.vec3(imu[w,0],imu[w,1],imu[w,2]))
    feet=contact[w,0]+contact[w,1]+contact[w,2]+contact[w,3]
    bad=contact[w,4]+contact[w,5]>0
    s[w,22]+=.002
    if phase[w]==1:s[w,11]+=.002
    s[w,15]=wp.max(s[w,15],pitch);s[w,7]=wp.max(s[w,7],tilt)
    lateral=wp.abs(q[w,1]-base_xy[w,1])
    s[w,9]=wp.max(s[w,9],lateral)
    reward=float(0.)

    if phase[w]==0 and s[w,0]==0.:
        reward-=.8*sliding;s[w,34]+=sliding

    if s[w,0]==0. and feet==4:
        s[w,29]=cx;s[w,37]=front;s[w,38]=hind


    if s[w,0]==0. and not bad and v[w,2]<=.08:
        lifted=float(0.);high=float(0.)
        for j in range(4):
            place=geom_pos[w,footids[j]]
            if contact[w,j]>0:
                if s[w,54+j]<0.:
                    s[w,58+j]=place[0];s[w,63+j]=place[2]
                s[w,54+j]=wp.abs(place[0]-s[w,58+j])
            elif s[w,54+j]>=0.:
                lifted+=1.
                up=wp.clamp(place[2]-s[w,63+j],0.,HEIGHT_CAP)
                high+=up;s[w,68]=wp.max(s[w,68],up)
        s[w,53]+=.002*lifted

        if feet>0:
            reward-=.002*(FOOT_LIFT*lifted+FOOT_HEIGHT*high);s[w,67]+=.002*high
        owe=STANCE_MOVE*wp.clamp(wp.max(wp.max(s[w,54],s[w,55]),wp.max(s[w,56],s[w,57]))-.03,0.,MOVE_CAP)
        reward-=owe-s[w,62];s[w,62]=owe
    if feet==0 and not bad and s[w,1]==0.:
        if s[w,2]==0.:
            s[w,18]=v[w,2];s[w,19]=imu[w,4];s[w,24]=pitch;s[w,23]=v[w,0]
        s[w,2]+=.002


        if s[w,0]==0. and s[w,18]<=.08:
            reward-=PREPUSH_AIR*.002;s[w,50]+=.002
        if s[w,2]>=.020 and s[w,18]>.08 and s[w,0]==0.:
            s[w,0]=1.;s[w,3]=s[w,18];s[w,4]=s[w,19];s[w,10]=s[w,23];s[w,71]=s[w,22]-s[w,2]


            ballistic=s[w,10]*2.*s[w,3]/9.81
            reward+=wp.clamp(s[w,3],0.,1.)+2.*wp.clamp(ballistic/goal[0],-.5,1.)

            reward-=.18*wp.pow(wp.max(0.,s[w,4]-2.),2.)+3.*wp.max(0.,s[w,24]-.1745)

            s[w,12]=.5*(wp.abs(s[w,37]-s[w,35])+wp.abs(s[w,38]-s[w,36]))
            reward-=4.*wp.max(0.,s[w,12]-.03)
    else:


        if s[w,0]==0. and feet>0 and not bad and acc<ACC_SUPPORT:
            reward-=PREPUSH_AIR*.002;s[w,50]+=.002
        if s[w,1]==0. and contact[w,5]>0:s[w,16]=1.
        if s[w,0]>0. and feet>0:
            if s[w,1]==0.:s[w,49]=s[w,22]
            s[w,1]=1.
        s[w,2]=0.
    if s[w,1]>0.:
        overspeed=float(0.)
        for j in range(12):
            overspeed=wp.max(overspeed,wp.abs(v[w,6+j])-20.)
        reward-=.002*(.2*wp.max(0.,acc/9.81-4.)+.1*overspeed)
        s[w,8]=wp.max(s[w,8],acc/9.81)


        fa=front-wp.max(s[w,35],s[w,37]);ha=hind-wp.max(s[w,36],s[w,38])
        if s[w,43]==0. and contact[w,0]+contact[w,1]>0:
            s[w,43]=1.;s[w,41]=fa;s[w,45]=front
        if s[w,44]==0. and contact[w,2]+contact[w,3]>0:
            s[w,44]=1.;s[w,42]=ha;s[w,46]=hind
        if s[w,43]>0.:
            s[w,41]=wp.min(s[w,41],fa);s[w,28]=wp.max(s[w,28],wp.abs(front-s[w,45]))
        if s[w,44]>0.:
            s[w,42]=wp.min(s[w,42],ha);s[w,28]=wp.max(s[w,28],wp.abs(hind-s[w,46]))
        if feet==0:s[w,47]+=.002
        if feet==4 and s[w,27]==0.:
            s[w,27]=1.;s[w,30]=cx;s[w,31]=cy;s[w,39]=wp.min(s[w,41],s[w,42])
        if s[w,27]>0.:
            s[w,28]=wp.max(s[w,28],wp.length(wp.vec2(cx-s[w,30],cy-s[w,31])))
            s[w,26]=wp.min(s[w,41],s[w,42])
        stable=feet==4 and tilt<.22 and wp.length(wp.vec3(v[w,0],v[w,1],v[w,2]))<.12 and wp.length(wp.vec3(v[w,3],v[w,4],v[w,5]))<.6


        if s[w,22]-s[w,49]>=HOLD_FROM:
            crept=wp.length(wp.vec3(v[w,0],v[w,1],v[w,2]))*.002
            reward-=HOLD_DRIFT*crept;s[w,52]+=crept
        s[w,5]=wp.where(stable,s[w,5]+.002,0.)
    sat_sum=float(0.);watts=float(0.);excess=float(0.);pose=float(0.)
    for j in range(12):
        sat_sum+=sat[w,j];watts+=power[w,j]
        if j%3==1:pose+=wp.abs(q[w,7+j]-.78)/8.
        if j%3==2:
            excess+=wp.max(0.,-2.5-q[w,7+j]);pose+=wp.abs(q[w,7+j]+1.5)/8.
    s[w,17]=wp.max(s[w,17],watts);s[w,21]+=sat_sum/12.*.002
    reward-=.002*(.45*sat_sum/12.+1.8*tilt*tilt+1.2*lateral+.3*excess+.002*wp.max(0.,watts-1200.))


    s[w,25]=tilt+.5*pose


    if s[w,1]==0. or s[w,22]-s[w,49]<=settle_time:
        s[w,51]=s[w,25];s[w,70]=tilt
    s[w,40]=dist_weight*wp.clamp(s[w,26]/goal[0],-2.,1.)-.05*wp.max(0.,s[w,8]-4.)-3.*s[w,9]-3.*wp.max(0.,s[w,28]-.05)-2.*s[w,51]-TILT_COST*wp.max(0.,s[w,70]-TILT_FREE)-TILT_BASE*s[w,70]


    clean=float(s[w,27]>0. and s[w,47]<=second_flight and s[w,22]-s[w,49]-s[w,5]<=settle_time)
    reached=float(s[w,26]>=goal[0])


    touched=float(0.)
    short=float(1.)
    if board_on==1:
        short=float(s[w,43]>0. and s[w,45]+FOOT_R<s[w,75]-BOARD_DEPTH)
        for k in range(3):
            if contact[w,6+k]>0 and s[w,72+k]==0.:
                s[w,72+k]=1.;reward-=wp.where(k==2,BOARD_TRUNK,BOARD_TOUCH)
            touched=wp.max(touched,s[w,72+k])
        if s[w,43]>0. and s[w,44]>0. and s[w,45]-FOOT_R>s[w,75] and s[w,46]-FOOT_R>s[w,75]:s[w,77]=1.
        clean=clean*(1.-touched);reached=s[w,77]
    ok=clean*reached
    if s[w,1]>0.:
        owed=s[w,40]+3.*clean*wp.where(reached>0.,1.,short*SHORT_SHARE*wp.clamp(s[w,26]/goal[0],0.,1.))
        reward+=owed-s[w,48];s[w,48]=owed
    if bad or tilt>1.0472:
        s[w,6]=1.;s[w,14]=1.;reward-=9.+s[w,48]
        if contact[w,5]>0:
            s[w,69]=1.;reward-=HEAD_FALL
    elif s[w,5]>=1. and s[w,22]-s[w,49]>=STILL_UNTIL:


        s[w,14]=1.
        s[w,13]=ok
        reward+=STAND_BONUS
    if s[w,14]>0.:s[w,32]=cx-s[w,33]
    s[w,20]+=reward


class BoardSim(Sim):


    def __init__(self):
        super().__init__();plain=self.m
        tree=ET.parse(ROOT/'jump.xml');root=tree.getroot()
        base=tree.find(".//body[@name='base']")
        robot_urdf=ROOT.parent/'go2_rl_lab/source/go2_rl_lab/go2_rl_lab/assets/urdf/go2.urdf'
        imu_origin=ET.parse(robot_urdf).find(".//joint[@name='imu_joint']/origin")
        assert imu_origin.get('rpy')=='0 0 0'
        ET.SubElement(base,'site',name='imu',pos=imu_origin.attrib['xyz'],size='.001')
        sensors=ET.SubElement(root,'sensor')
        for tag in ['accelerometer','gyro']:ET.SubElement(sensors,tag,site='imu')
        contact=root.find('contact') if root.find('contact') is not None else ET.SubElement(root,'contact')
        ET.SubElement(contact,'exclude',body1='world',body2='obstacle_body')
        m=mj.MjModel.from_xml_string(ET.tostring(root,encoding='unicode'))
        m.opt.ls_iterations=max(100,m.opt.ls_iterations)
        m.dof_solref[6:]=[.004,1.];m.dof_solimp[6:,:2]=[.998,.9995];m.dof_frictionloss[6:]=.2
        self.board_geom=m.geom('obstacle').id;self.board_body=m.body('obstacle_body').id

        m.body_mass[self.board_body]=0.;m.body_inertia[self.board_body]=0.;mj.mj_setConst(m,mj.MjData(m))
        assert self.board_geom==plain.ngeom and self.board_body==plain.nbody,'the obstacle has to come after everything of the robot'
        differ=[]
        for name in dir(plain):
            if name.startswith('_') or name.startswith('name') or name in ('names','signature','nbuffer','nnames','nnames_map','ngeom','nbody','nmocap','nbvh','nbvhstatic','nexclude','exclude_signature'):continue
            a=getattr(plain,name,None);b=getattr(m,name,None)
            if not isinstance(a,np.ndarray):
                if isinstance(a,(int,float)) and a!=b:differ.append(name)
                continue
            if name.startswith('key_m'):continue
            if a.shape==b.shape:ok=np.array_equal(a,b)
            elif a.ndim>=1 and b.shape[1:]==a.shape[1:] and b.shape[0]==a.shape[0]+1:
                ok=np.array_equal(b[:a.shape[0]],a)
            else:ok=False
            if not ok:differ.append(name)
        for name in dir(plain.opt):
            if name.startswith('_'):continue
            a=getattr(plain.opt,name);b=getattr(m.opt,name)
            if callable(a):continue
            if (not np.array_equal(a,b)) if isinstance(a,np.ndarray) else a!=b:differ.append('opt.'+name)
        assert not differ,f'the model with the board differs from physics.Sim in {differ}'
        self.m=m;self.d=mj.MjData(m)
        self.mass0=m.body_mass.copy();self.ipos0=m.body_ipos[self.base].copy();self.inertia0=m.body_inertia[self.base].copy()
        self.payload_ipos=m.body_ipos[self.payload].copy();self.payload_inertia=m.body_inertia[self.payload].copy()


class Batch:
    def __init__(self,n,solver_iterations=800,board=False,dist_weight=3.,drive=0):
        self.n=n;self.board_on=bool(board);self.board_h=0.;self.board_c=BOARD_NOMINAL;self.drive=int(drive)


        self.dist_weight=float(dist_weight)
        if board:


            import mujoco_warp._src.collision_convex as convex
            convex.MJ_MAX_EPAHORIZON=max(convex.MJ_MAX_EPAHORIZON,EPA_HORIZON)
        self.cpu=BoardSim() if board else Sim();sim=self.cpu
        self.stance_effort=[]
        for sample in STANCE:
            if 't_start_s' not in sample:
                self.stance_effort.append(np.zeros(12));continue
            name=sample['source'].removeprefix('real_').removesuffix('_ppo')
            with np.load(PACK/'data/real'/f'{name}.npz') as bag:
                t=bag['t'];start=sample['t_start_s']
                window=(t>=start)&(t<start+sample['duration_s'])
                assert window.any()
                self.stance_effort.append(np.median(bag['tau_est'][window],axis=0))


        self.stance_recorded=[np.array(e) for e in self.stance_effort]
        self.stance_missing=[k for k,e in enumerate(self.stance_recorded) if np.abs(e).max()<.5]
        self.stance_effort=[self.holding_torque(sample) for sample in STANCE]
        sim.m.jnt_range[3::3,0]=-2.5
        if self.drive==1:


            sim.m.jnt_range[3::3,0]=KNEE_LIMIT_1202
            room=np.array([max(TOP_1202[int(j%3==2)],BRAKE_1202[int(j%3==2)])+1. for j in range(12)])
            sim.m.jnt_actfrcrange[1:]=np.stack([-room,room],1)
        sim.m.opt.iterations=max(sim.m.opt.iterations,solver_iterations)
        sim.m.opt.ls_iterations=max(200,sim.m.opt.ls_iterations)
        assert sim.m.opt.timestep==DT

        self.fields=['body_mass','body_inertia','body_ipos','body_subtreemass','dof_invweight0','body_invweight0','actuator_acc0','geom_friction']
        self.m=mw.put_model(sim.m,batch_sizes={k:n for k in self.fields+['dof_frictionloss']})
        self.d=mw.make_data(sim.m,nworld=n,nconmax=48,njmax=160)
        for k,shape in [('current',(n,12)),('ring',(n,8,12)),('pars',(n,3)),('mu',(n,12)),('offset',(n,12)),('scale',(n,12)),('cmd',(n,12)),('sat',(n,12)),('power',(n,12)),('peaks',(n,12,5)),('s',(n,NSTAT)),('base_xy',(n,2)),('goal',(1,)),('ff',(n,12)),('ffmode',(n,12)),('ffring',(n,8,12))]:
            setattr(self,k,wp.zeros(shape,dtype=float))
        self.ffring.fill_(1.e9)
        for k,shape in [('tick',(1,)),('flags',(n,9 if board else 6)),('enabled',(1,)),('phase',(n,)),('faults',(n,))]:
            setattr(self,k,wp.zeros(shape,dtype=int))
        lut=np.full(sim.m.ngeom,4,dtype='i');lut[sim.feet]=np.arange(4)
        for name in ['base_cyl1','base_sphere1']:lut[sim.m.geom(name).id]=5
        self.lut=wp.array(lut,dtype=int)

        side=np.full(sim.m.ngeom,2,dtype='i')
        for g in range(sim.m.ngeom):
            body=sim.m.body(sim.m.geom_bodyid[g]).name
            if body[:2] in ('FL','FR'):side[g]=0
            elif body[:2] in ('RL','RR'):side[g]=1
        self.side=wp.array(side,dtype=int);self.board_geom=sim.board_geom if board else -1
        self.robot_geoms=[g for g in range(sim.m.ngeom) if sim.m.geom_bodyid[g] not in (0,getattr(sim,'board_body',-1))]
        self.footids=wp.array(sim.feet,dtype=int);self.prevfeet=wp.zeros((n,4),dtype=wp.vec3)
        self.T={k:wp.to_torch(getattr(self,k)) for k in ('current','ring','pars','mu','offset','scale','cmd','s','phase','base_xy','goal','peaks','ff','ffmode','ffring')}
        self.T.update({k:wp.to_torch(getattr(self.d,k)) for k in ('qpos','qvel','sensordata','xmat','overflow','geom_xpos')})
        self.T['qpos'][:,3]=1.; self.T['pars'][:,1]=1.;self.T['scale'].fill_(1.);self.T['qpos'][:,2]=.34
        self.advance();wp.synchronize()
        with wp.ScopedCapture() as rec:self.advance()
        self.graph=rec.graph
    def advance(self):
        d=self.d
        wp.launch(apply_motor,(self.n,12),[self.tick,self.current,self.ring,d.qpos,d.qvel,self.pars,self.mu,self.offset,self.scale,d.ctrl,self.m.dof_frictionloss,self.cmd,self.sat,self.power,self.peaks,self.s,self.enabled,self.drive,self.ff,self.ffmode,self.ffring])
        mw.step(self.m,d);wp.launch(latch_overflow,self.n,[d.overflow,self.faults]);self.flags.zero_()
        wp.launch(contact_flags,d.contact.dist.shape[0],[d.nacon,d.contact.worldid,d.contact.geom,d.contact.dist,self.lut,self.cpu.floor,self.flags,self.board_geom,self.side])
        wp.launch(score,self.n,[self.phase,self.s,d.qpos,d.qvel,d.sensordata,self.flags,self.base_xy,self.sat,self.power,self.enabled,self.goal,self.tick,self.footids,d.geom_xpos,self.prevfeet,LATERAL_LIMIT,SECOND_FLIGHT,SETTLE_TIME,int(self.board_on),float(self.dist_weight)])
    def holding_torque(self,sample):


        sim=self.cpu;m,d=sim.m,sim.d
        p,r=np.deg2rad([sample['pitch_deg'],sample['roll_deg']])*.5
        sim.reset(np.array(sample['q']),[np.cos(r)*np.cos(p),np.sin(r)*np.cos(p),np.cos(r)*np.sin(p),-np.sin(r)*np.sin(p)])
        J=[]
        for g in sim.feet:
            jac=np.zeros((3,m.nv));mj.mj_jac(m,d,jac,None,d.geom_xpos[g],m.geom_bodyid[g]);J.append(jac[2])
        J=np.array(J);use=np.ones(4,dtype=bool);force=np.zeros(4)
        for _ in range(3):
            force[:]=0.;force[use]=np.linalg.lstsq(J[use][:,:6].T,d.qfrc_bias[:6],rcond=None)[0]
            if (force>=0.).all():break
            use&=force>=0.
        return d.qfrc_bias[6:]-J[:,6:].T@force

    def reset(self,seed,goal,setting=None):


        rng=np.random.default_rng(seed);T=self.T;n=self.n;sim=self.cpu
        def put(k,v):T[k].copy_(torch.as_tensor(v,device='cuda',dtype=T[k].dtype))

        bank=256 if setting is None else 1
        bank=min(n,bank);rows={k:[] for k in self.fields}
        for _ in range(bank):
            mass=rng.uniform(15.2,17.2);com=rng.uniform(-.01,.025);floor=rng.uniform(.3,1.)
            if setting is not None:mass=setting.get('mass',16.2);com=setting.get('com',.0075);floor=setting.get('floor',.8)
            head_kg=rng.uniform(0,1.) if setting is None else setting.get('head_kg',0.)
            sim.reset(np.tile([0.,.78,-1.50],4),[1,0,0,0],mass,com,floor,head_kg)
            for k in rows:rows[k].append(getattr(sim.m,k).copy())
        assignment=rng.integers(bank,size=n)
        gate=np.zeros(n,dtype=bool);moved=np.zeros(n,dtype=int)
        if setting is None and GATE_SHARE>0.:


            own=np.random.default_rng(seed+77003)
            gate=own.random(n)<GATE_SHARE
            moved=own.integers(8,size=n)
            for g in range(GATE_MODELS):
                kind=g%4
                sim.reset(np.tile([0.,.78,-1.50],4),[1,0,0,0],own.uniform(15.2,17.2) if kind==0 else 16.2,
                          own.uniform(-.01,.025) if kind==1 else .0075,own.uniform(.3,1.) if kind==2 else .8,0.)
                for k in rows:rows[k].append(getattr(sim.m,k).copy())
            assignment[gate]=(bank+4*own.integers(GATE_MODELS//4,size=n)+np.minimum(moved,3))[gate]
        for k,values in rows.items():
            out=wp.to_torch(getattr(self.m,k));out.copy_(torch.as_tensor(np.stack(values)[assignment],device='cuda',dtype=out.dtype))
        mw.reset_data(self.m,self.d);T['goal'].fill_(goal)
        stance_ids=rng.integers(len(STANCE),size=n)
        if setting and 'stance' in setting:stance_ids[:]=int(setting['stance'])
        st=[STANCE[i] for i in stance_ids];angles=np.deg2rad([[x['pitch_deg'],x['roll_deg']] for x in st])*.5
        p,r=angles.T
        if setting is None:
            field_pitch=2.*np.rad2deg(p)
            pitch=np.where(rng.random(n)<.25,rng.uniform(-12.,2.,n),field_pitch+rng.uniform(-1.,1.,n))
            if ALIGNED[0]:pitch=field_pitch+rng.uniform(-ALIGNED_PITCH,ALIGNED_PITCH,n)
            p=np.deg2rad(np.clip(pitch,-12.,2.))*.5
        elif 'stance' not in setting:
            p=np.full(n,np.deg2rad(setting.get('pitch_deg',-6.))*.5)
            if ALIGNED[0] and 'pitch_deg' not in setting:p=angles[:,0]
        pose=np.stack([np.cos(r)*np.cos(p),np.sin(r)*np.cos(p),np.cos(r)*np.sin(p),-np.sin(r)*np.sin(p)],1)
        T['qpos'][:,3:7].copy_(torch.as_tensor(pose,device='cuda'))
        T['qpos'][:,7:].copy_(torch.as_tensor(np.array([x['q'] for x in st])+rng.uniform(-.05,.05,(n,12)),device='cuda'))
        mw.forward(self.m,self.d)
        T['qpos'][:,2]+=.022-T['geom_xpos'][:,sim.feet.tolist(),2].amin(dim=1);mw.forward(self.m,self.d)

        mu=np.clip(np.repeat(rng.uniform(.22,.42,(n,4)),3,axis=1)+rng.uniform(-.03,.03,(n,12)),.22,.42)
        pars=np.column_stack([rng.uniform(0,.4,n),rng.uniform(.8,1,n),rng.integers(2,8,n)])
        if setting is None:


            weak=(rng.random(n)<WEAK_SHARE/(1.-GATE_SHARE))&~gate
            mu[weak]=np.clip(np.repeat(rng.uniform(.38,.42,(n,4)),3,axis=1)+rng.uniform(-.03,.03,(n,12)),.22,.42)[weak]
            pars[weak,0]=rng.uniform(.32,.4,n)[weak]
            mu[gate&(moved!=3)]=.31;pars[gate&(moved!=4),0]=0.;pars[gate&(moved!=5),1]=1.;pars[gate&(moved!=6),2]=4
            if gate.any():


                mu[gate&(moved==3)]=own.uniform(.20,.42,(n,1))[gate&(moved==3)]
        if setting is not None:
            mu[:] =setting.get('mu',.31);pars[:]=[setting.get('extra',0.),setting.get('speed',1.),round(setting.get('delay',8)/2)]
        offset=rng.uniform(0,.6,(n,12)) if setting is None else np.full((n,12),setting.get('friction_offset',.2))
        offset[gate]=.2
        put('mu',mu);put('pars',pars);put('offset',offset);put('scale',rng.uniform(.95,1.05,(n,12)) if setting is None else np.full((n,12),setting.get('strength',1.)))

        own_acc=np.random.default_rng(seed+88001)
        air=own_acc.uniform(*ACC_AIR_SCALE,n) if setting is None else np.full(n,setting.get('acc_air',1.))
        ground=own_acc.uniform(*ACC_GROUND,n) if setting is None else np.full(n,setting.get('acc_ground',.2))
        self.acc_air=torch.as_tensor(air,device='cuda',dtype=torch.float32);self.acc_ground=torch.as_tensor(ground,device='cuda',dtype=torch.float32)
        self.faults.zero_();self.enabled.zero_();self.tick.zero_();self.s.zero_();self.phase.zero_()


        effort=np.asarray(self.stance_effort)[stance_ids];derate=np.maximum(pars[:,:1],1e-6)
        wanted=np.minimum(np.abs(effort),.99*5./derate)
        drive=10./derate*(1.-np.sqrt(1.-derate*wanted/5.))
        strength=T['scale'].cpu().numpy()
        preload=torch.as_tensor(np.sign(effort)*drive/strength/60.,device='cuda',dtype=torch.float32)
        T['current'][:]=T['qpos'][:,7:]+preload;T['ring'][:]=T['current'][:,None,:]
        T['ff'].zero_();T['ffmode'].zero_();T['ffring'].fill_(1.e9)


        for _ in range(SETTLE_STEPS):wp.capture_launch(self.graph)
        self.start_pose=T['current'].clone().view(n,4,3)
        T['base_xy'][:]=T['qpos'][:,:2];self.peaks.zero_()
        feet_x=T['geom_xpos'][:,sim.feet.tolist(),0];centroid=feet_x.mean(dim=1)
        T['s'][:,33]=centroid;T['s'][:,29]=centroid
        for k in (35,37):T['s'][:,k]=feet_x[:,:2].mean(dim=1)
        for k in (36,38):T['s'][:,k]=feet_x[:,2:].mean(dim=1)
        T['s'][:,54:58]=-1.
        if self.board_on:


            h=float(setting.get('board',self.board_h)) if setting else float(self.board_h)
            clear=np.full(n,setting.get('clearance',BOARD_NOMINAL)) if setting is not None else np.random.default_rng(seed+99017).uniform(self.board_c,self.board_c+BOARD_FAR,n)
            rb=torch.as_tensor(sim.m.geom_rbound[self.robot_geoms],device='cuda',dtype=torch.float32)
            near=(T['geom_xpos'][:,self.robot_geoms,0]+rb).amax(dim=1)+torch.as_tensor(clear,device='cuda',dtype=torch.float32)
            mocap=wp.to_torch(self.d.mocap_pos).view(n,-1,3)
            mocap[:,0,0]=near+BOARD_DEPTH/2.;mocap[:,0,1]=T['qpos'][:,1];mocap[:,0,2]=(h-.5) if h>0. else -2.
            T['s'][:,75]=near+BOARD_DEPTH;T['s'][:,76]=h
        self.enabled.fill_(1)
        self.priv=torch.cat([T['mu'],T['pars'][:,:3]*torch.tensor([1.,1.,.14],device='cuda'),T['offset'],T['scale'],wp.to_torch(self.m.body_mass)[:,sim.base:sim.base+1]*.1,wp.to_torch(self.m.geom_friction)[:,sim.floor,:1],wp.to_torch(self.m.body_ipos)[:,sim.base,:1]*10],1)
