from pathlib import Path
import argparse,fcntl,hashlib,json,math,time
import numpy as np
import torch
from torch import nn
import warp as wp
from mujoco_warp._src.types import OverflowType
import jump_env
from jump_env import STILL_UNTIL,Batch,STANCE,DT,LATERAL_LIMIT,SETTLE_LIMIT,SECOND_FLIGHT,SETTLE_TIME,ACC_AIR,BOARD_NOMINAL,BOARD_FAR
from physics import RUN

CALIBRATED=RUN.parent/'field_guide_hop_20261125'
THRESHOLDS=(.2,.3,.4,.5,.6,.7,.8)
GOAL_START,GOAL_END,GOAL_STEP=.3,.6,.05


BOARD_START,BOARD_STEP,BOARD_END=.01,.025,.25


BOARD_CLEAR_START,BOARD_CLEAR_STEP=-.03,.01
BOARD_LEVELS=(.10,.15,.20)
BOARD_RAISE,BOARD_LOWER=.80,.50
BOARD_GOAL=.62


LAUNCH_LIMITS=dict(foot_lift_s=.05,stance_moved_m=.03,prepush_air_s=.02)


FOLD_START,FOLD_END,FOLD_SHRINK=1.,.03,.98
FOLD_HEALTH=dict(falls=.02,no_flight=.02,success=.70)
def fold_of(checkpoint):

    record=Path(checkpoint).with_name(Path(checkpoint).name.replace('policy_','gate_')).with_suffix('.json')
    return json.loads(record.read_text()).get('fold_step') if record.exists() else None
def crouch_of(checkpoint):

    record=Path(checkpoint).with_name(Path(checkpoint).name.replace('policy_','gate_')).with_suffix('.json')
    return json.loads(record.read_text()).get('crouch') if record.exists() else None


CROUCH_SHALLOW=dict(T=.72,dz=.14,height=.19,ahead=.035,ahead_max=.065,calf=1.18,calf_world=1.32,level_centre=.01,clock=.10,measured=True,hold=.4,hold_mean=.3,level=.148,land_filter=.3)
CROUCH=dict(T=.95,dz=.22,height=.125,ahead=.035,ahead_max=.065,calf=1.18,calf_world=1.32,level_centre=.01,clock=.10,measured=True,hold=.4,hold_mean=.3,level=.05,land_filter=.3,knee_min=-2.65)
L_THIGH=L_CALF=.213
HIP_X=.1934
class Crouch:

    def __init__(self,T,n,par):
        self.par=par;self.n=n;self.T=T
        self.cmd0=T['current'].reshape(n,4,3)[:,:,1:].clone()
        joint=T['qpos'][:,7:].reshape(n,4,3)[:,:,1:];joint=joint+.003*torch.randn_like(joint)
        self.th0=joint[:,:,0];self.kn0=joint[:,:,1]
        self.fx=-L_THIGH*torch.sin(self.th0)-L_CALF*torch.sin(self.th0+self.kn0)
        self.fz=-L_THIGH*torch.cos(self.th0)-L_CALF*torch.cos(self.th0+self.kn0)


        q=T['qpos'];self.pitch0=torch.asin((2.*(q[:,3]*q[:,5]-q[:,6]*q[:,4])).clamp(-1,1))+(np.pi/180.)*(torch.rand(n,device='cuda')*2.-1.)
        self.tilt=torch.zeros(n,4,device='cuda')
        if par.get('level') is not None:
            half=HIP_X*torch.tan((-par['level']-self.pitch0).clamp(min=0.))
            self.tilt=torch.stack([half,half,-half,-half],1)
        want=torch.full((n,1),par['dz'],device='cuda')
        if par.get('height'):want=((-self.fz).mean(1,keepdim=True)-par['height']).clamp(0.,par['dz'])
        base=self.fx.mean(1,keepdim=True);best=None


        limit=par['calf']
        if par.get('calf_world'):
            limit=(par['calf_world']+self.pitch0)[:,None]
        for ahead in np.arange(par['ahead'],par.get('ahead_max',par['ahead'])+1e-9,.01):
            self.shift=(base+float(ahead)).clamp(min=0.)
            lo=torch.zeros(n,1,device='cuda');hi=want.clone()
            steep=lambda depth:(sum(self.pose(1.,depth))>=-limit).all(1,keepdim=True)
            full=steep(hi)
            for _ in range(12):
                mid=.5*(lo+hi);ok=steep(mid);lo=torch.where(ok,mid,lo);hi=torch.where(ok,hi,mid)
            depth=torch.where(full,want,lo)
            fits=depth>=want-1e-4
            if best is None:best=(depth,self.shift,fits)
            else:


                take=fits&~best[2]
                best=(torch.where(take,depth,best[0]),torch.where(take,self.shift,best[1]),best[2]|fits)
        self.depth,self.shift=best[0],best[1]


        self.arm0=self.arms(self.th0,self.kn0,self.fx);pairs=lambda v:v.reshape(n,2,-1)
        bias0=self.cmd0-joint
        self.load0=((pairs(bias0)*pairs(self.arm0)).sum(-1)/(pairs(self.arm0)**2).sum(-1).clamp(min=1e-6)).clamp(min=0.)
        self.weight=self.load0.sum(1,keepdim=True).clamp(min=1e-6)
        self.feet0=torch.stack([HIP_X+self.fx[:,:2].mean(1),-HIP_X+self.fx[:,2:].mean(1)],1)
        self.centre=self.feet0[:,1:2]+self.load0[:,:1]/self.weight*(self.feet0[:,:1]-self.feet0[:,1:2])
        self.base=T['qpos']
        self.bias0=bias0
    @staticmethod
    def arms(th,kn,fx):return torch.stack([fx,-L_CALF*torch.sin(th+kn)],-1)
    def pose(self,x,depth):
        gx=self.fx-x*self.shift;gz=self.fz+x*(depth+self.tilt)
        kn=-torch.acos(((gx*gx+gz*gz-L_THIGH**2-L_CALF**2)/(2*L_THIGH*L_CALF)).clamp(-1,1))
        return torch.atan2(-gx,-gz)-torch.atan2(L_CALF*torch.sin(kn),L_THIGH+L_CALF*torch.cos(kn)),kn
    def command(self,elapsed):

        x=min(1.,(elapsed+.0215)/self.par['T']);x=x*x*(3-2*x)
        th,kn=self.pose(x,self.depth)
        feet=self.feet0-x*self.shift
        if self.par.get('measured'):
            now=self.T['qpos'][:,7:].reshape(self.n,4,3)[:,:,1:];now=now+.003*torch.randn_like(now)
            mx=-L_THIGH*torch.sin(now[:,:,0])-L_CALF*torch.sin(now[:,:,0]+now[:,:,1])
            feet=torch.stack([HIP_X+mx[:,:2].mean(1),-HIP_X+mx[:,2:].mean(1)],1)
        centre=self.centre
        if self.par.get('level_centre') is not None:


            q=self.base;pitch=torch.asin((2.*(q[:,3]*q[:,5]-q[:,6]*q[:,4])).clamp(-1,1))+(np.pi/180.)*(torch.rand(self.n,device='cuda')*2.-1.)
            high=-(self.fz+x*(self.depth+self.tilt)).mean(1)
            centre=torch.maximum(centre,(self.par['level_centre']+high*torch.tan(pitch))[:,None])
        front=((centre-feet[:,1:2])/(feet[:,:1]-feet[:,1:2])).clamp(0.,1.)
        load=torch.cat([self.weight*front,self.weight*(1.-front)],1).repeat_interleave(2,dim=1)
        effort=load[:,:,None]*self.arms(th,kn,self.fx-x*self.shift)
        blend=min(1.,3.*x);bias=(1.-blend)*self.bias0+blend*effort
        return th+bias[:,:,0],kn+bias[:,:,1]
LOGSTD_MIN,LOGSTD_MAX=math.log(.06),math.log(.5)


BOARD_LOGSTD_MIN=math.log(.08)
KL_TARGET=.01
ACTOR_EPOCHS,ACTOR_BATCH=5,262144
ACTOR_LR=(.00001,.0001,.0003)
STEPS=200
TRUTH=20
TABLE=[[1.13,-2.3],[.42,-.86],[.73,-1.55],[.78,-1.50]]
BOUND=1.5


CAPS_T,CAPS_S=1.,1.
CAPS_NOISE=dict(q=.01,dq=1.,up=.01,gyro=.3,acc=2.,last=.1)
FAR_LOGSTD_MIN=math.log(.08)
def caps_noise():

    c=CAPS_NOISE;frame=[c['q']]*12+[c['dq']*.08]*12+[c['up']]*3+[c['gyro']*.2]*3+[c['acc']/15.]*3+[0.]*4+[c['last']]*4
    return torch.tensor(frame*5,device='cuda',dtype=torch.float32)
def offset_of(mu):

    u=mu.tanh();return .32*u+.68*u**3


GUIDE_SWEEP=dict(mu=[.2,.25,.31,.37,.42],extra=[0,.2,.4],speed=[.8,1.],mass=[15.2,16.2,17.2],com=[-.01,0.,.01,.025],
                 floor=[.3,.5,.8],delay=[4,8,14],stance=list(range(len(STANCE))))
WEAK=dict(mu=.42,extra=.4)

QUICK=[('nominal',{}),('weak',WEAK),('mu=0.42',{'mu':.42}),('extra=0.4',{'extra':.4}),('floor=0.3',{'floor':.3})]


REAL_LIKE=('reallike',{'mu':.37})


ACC_FRAMES=10
ACC_STEPS=(2,3)
FLIGHT_BELOW,LANDING_ABOVE=5.,12.
PANEL_SEEDS,SWEEP_SEEDS=3,4


class SolverIterationLimit(RuntimeError):
    pass


FF=dict(stop=-1.25,knee_from=[.02,.01],knee=[1.,.945],thigh_early=[2.7,2.8],thigh_late=[-19.7,-4.0],thigh_switch=[.11,.093],thigh_gain=20.,blind=True)
BLIND=dict(blind=True,torque=False)
FF['torque']=True
FF_STD=.15
class Policy(nn.Module):
    def __init__(self,ff=False):
        super().__init__()
        self.actor=nn.Sequential(nn.Linear(205,64),nn.Tanh(),nn.Linear(64,4))
        self.critic=nn.Sequential(nn.Linear(205+42+TRUTH,128),nn.Tanh(),nn.Linear(128,64),nn.Tanh(),nn.Linear(64,1))
        self.logstd=nn.Parameter(torch.zeros(4))
        self.ff=ff
        if ff:

            self.push=nn.Linear(64,4);nn.init.zeros_(self.push.weight);nn.init.zeros_(self.push.bias)
            self.logstd_push=nn.Parameter(torch.full((4,),math.log(FF_STD)))
    def value(self,o,priv,truth):return self.critic(torch.cat([o,priv,truth],-1)).squeeze(-1)
    @staticmethod
    def flying(o):return ((o[:,199]>.5)|(o[:,200]>.5))[:,None]
    def act(self,o):
        if not self.ff:return self.actor(o)
        h=self.actor[1](self.actor[0](o));return torch.where(self.flying(o),self.actor[2](h),self.push(h))
    def spread(self,o):return self.logstd if not self.ff else torch.where(self.flying(o),self.logstd,self.logstd_push)
    def logp(self,a,mu,o=None):
        ls=self.logstd if (o is None or not self.ff) else self.spread(o)
        return (-.5*((a-mu)/ls.exp()).square()-ls-.91893853).sum(-1)
    def policy_parameters(self):return list(self.actor.parameters())+[self.logstd]+(list(self.push.parameters())+[self.logstd_push] if self.ff else [])


def check_calibration(drive=0):


    if drive==1:
        gate=json.loads((RUN/'calibration_1202.json').read_text())
        if hashlib.sha256((RUN/'drive_1202.py').read_bytes()).hexdigest()!=gate['sha256']['drive_1202.py'] or gate.get('passed') is not True:
            raise RuntimeError('drive_1202.py has not passed its replay gate as it is; run tools_real/replay_official.py --gate')
    record=json.loads((RUN/'calibration.json').read_text())
    for name,digest in record['sha256'].items():
        if hashlib.sha256((RUN/name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError(f'{name} differs from the calibrated version; repeat the guide replay gate first')
    gate=json.loads((CALIBRATED/'guide_replay_gate.json').read_text())
    if not (gate.get('identification_passed') is True and gate.get('pessimistic_vz_mps',9.)<=1.5
            and gate.get('nominal_replay_count',0)>1 and (CALIBRATED/'gpu_reference_check.json').is_file()):
        raise RuntimeError(f'Guide replay gate is incomplete; see {CALIBRATED}/guide_replay_gate.json')


def summarize(s):

    air=s[:,0]>0;land=s[:,1]>0
    stood=air&(s[:,5]>=1.)&(s[:,6]==0.);settle=s[:,22]-s[:,5]-s[:,49]


    written=stood&(settle<=SETTLE_TIME)
    clean=written&(s[:,47]<=SECOND_FLIGHT)
    before=stood&(s[:,9]<LATERAL_LIMIT)&(s[:,28]<SETTLE_LIMIT)
    def spread(x,ok):return [round(float(v),4) for v in np.quantile(x[ok],[.1,.5,.9])] if ok.any() else None
    board={}
    if s.shape[1]>77 and (s[:,76]>0).any():

        touched=s[:,72:75].max(1)>0
        board=dict(board_m=round(float(np.median(s[:,76])),4),board_clean=int((clean&(s[:,77]>0)&~touched).sum()),board_cleared=int((s[:,77]>0).sum()),
                   board_touch=dict(front_legs=int((s[:,72]>0).sum()),hind_legs=int((s[:,73]>0).sum()),trunk=int((s[:,74]>0).sum())),
                   board_far_edge_m=round(float(np.median(s[:,75]-s[:,35])),4),


                   timeouts_clear_of_board=int(((s[:,14]==0)&~touched).sum()),


                   unstable_clear_of_board=int((~(air&(s[:,5]>=1.))&~touched).sum()),unclean_clear_of_board=int((air&(s[:,5]>=1.)&~clean&~touched).sum()))
    return board|dict(n=len(s),air=int(air.sum()),stable=int((air&(s[:,5]>=1.)).sum()),clean=int(clean.sum()),success=int(s[:,13].sum()),
                clean_at={f'{d:.1f}':int((clean&(s[:,26]>=d)).sum()) for d in THRESHOLDS},
                reached_at={f'{d:.1f}':int((written&(s[:,26]>=d)).sum()) for d in THRESHOLDS},settle_s=spread(settle,stood),
                v5_clean_at={f'{d:.1f}':int((before&(s[:,26]>=d)).sum()) for d in THRESHOLDS},

                sideways_m=spread(s[:,9],stood),sideways_over_limit=int((stood&(s[:,9]>=LATERAL_LIMIT)).sum()),
                falls=int(s[:,6].sum()),timeouts=int((s[:,14]==0).sum()),head_first=int(s[:,16].sum()),head_fall=int(s[:,69].sum()),nose_over45=int((s[:,15]>np.pi/4).sum()),
                distance_m=spread(s[:,26],stood),takeoff_vz_mps=spread(s[:,3],air),takeoff_vx_mps=spread(s[:,10],air),
                nose_rate_p95=float(np.quantile(s[air,4],.95)) if air.any() else None,
                landing_g_p95=float(np.quantile(s[land,8],.95)) if land.any() else None,
                push_duration_s=float(np.median(s[air,11])) if air.any() else None,


                takeoff_at_s=float(np.median(s[air,71])) if air.any() else None,
                slide_before_push_m_p90=float(np.quantile(s[:,34],.9)),peak_positive_power_W=float(s[:,17].max()),
                saturated_s_p90=float(np.quantile(s[:,21],.9)),

                stance_shift_before_push_m=spread(s[:,12],air),posture_error_rad=spread(s[:,25],air&(s[:,5]>=1.)),

                posture_counted_rad=spread(s[:,51],air&(s[:,5]>=1.)),


                tilt_counted_rad=spread(s[:,70],land&(s[:,6]==0)),


                prepush_air_s=spread(s[:,50],air),no_flight=int((~air).sum()),


                foot_lift_s=spread(s[:,53],air),stance_moved_m=spread(np.maximum(s[:,54:58].max(1),0.),air),


                foot_height_m=spread(s[:,68],air),foot_height_m_s=spread(s[:,67],air),

                hold_drift_m=spread(s[:,52],stood),

                travel_after_touchdown_m=spread(s[:,28],land),second_flight=int((land&(s[:,47]>.02)).sum()),


                stance_travel_m=spread(s[:,32],stood))


@torch.no_grad()
def collect(env,net,seed,goal,setting=None,learn=True,fold=None,crouch=None,long_at=None):
    n=env.n;T=env.T;env.reset(seed,goal,setting)
    torch.manual_seed(seed)
    jitter=np.random.default_rng(seed+4021)
    sampler=np.random.default_rng(seed+5171);acc_wait=int(sampler.integers(1,ACC_STEPS[1]+1))
    acc_held=T['sensordata'][:,:3].clone();acc_frames=acc_held[None].repeat(ACC_FRAMES,1,1);acc_at=0
    contacts=wp.to_torch(env.flags);acc_air=torch.tensor(ACC_AIR,device='cuda')
    label_at=torch.full((n,2),float('nan'),device='cuda')
    z=lambda *shape:torch.zeros(shape,device='cuda')
    last=z(n,4);prev=z(n,4);ready=z(n);elapsed=0.;hist=None;phase=T['phase'];time_residual=0.;longs=[]
    at_long=None
    held=torch.randn(n,4,device='cuda')
    table=torch.tensor(TABLE,device='cuda')
    thigh_min=torch.tensor(env.cpu.m.jnt_range[[2,5,8,11],0].copy(),device='cuda',dtype=torch.float32)
    thigh_max=torch.tensor(env.cpu.m.jnt_range[[2,5,8,11],1].copy(),device='cuda',dtype=torch.float32)
    feet=env.cpu.feet.tolist()
    script=Crouch(T,n,crouch) if crouch else None
    hold=crouch.get('hold') if crouch else None;landed_for=z(n);frozen=torch.zeros(n,dtype=torch.bool,device='cuda')
    smooth=crouch.get('hold_mean') if crouch else None;mean=None;was_frozen=frozen
    land=crouch.get('land_filter') if crouch else None
    ffc=crouch.get('ff') if crouch else None
    if ffc:ff_two=lambda key:torch.tensor(ffc[key],device='cuda',dtype=torch.float32)


    land_n=z(n);land_du2=z(n);land_flip=z(n);land_dc=z(n)
    if learn:
        obsbuf=torch.empty((STEPS,n,205),device='cuda');acts=z(STEPS,n,4);truths=z(STEPS,n,TRUTH)
        values=z(STEPS,n);lps=z(STEPS,n);rewards=z(STEPS,n);live=torch.empty((STEPS,n),dtype=torch.bool,device='cuda')
        mine=torch.empty((STEPS,n),dtype=torch.bool,device='cuda')
    def truth(t):


        s=T['s'];x=T['geom_xpos'][:,feet,0]
        return torch.stack([x[:,:2].mean(1)-s[:,35],x[:,2:].mean(1)-s[:,36],T['qpos'][:,0]-T['base_xy'][:,0],T['qpos'][:,2],T['qvel'][:,0],T['qvel'][:,2],
                            s[:,26],s[:,27],s[:,28],s[:,9],s[:,5],s[:,12],s[:,0],s[:,1],s[:,51],torch.full_like(s[:,0],t/STEPS),
                            s[:,41],s[:,42],s[:,43],s[:,44]],1)
    def observation(first=False):
        nonlocal ready,hist
        q=T['qpos'][:,7:];v=T['qvel'][:,6:];sensor=T['sensordata'].clone();sensor[:,:3]=acc_frames.mean(0);accnorm=sensor[:,:3].norm(dim=-1)
        orig=phase.clone()

        extending=v[:,2::3].reshape(n,2,2).mean(-1).amax(-1)>.9
        next_phase=torch.where((orig==0)&extending,1,orig)
        ready=torch.where(accnorm<FLIGHT_BELOW,ready+1,0)
        next_phase=torch.where((orig<=1)&(ready>=2),2,next_phase)
        phase.copy_(torch.where((orig==2)&(accnorm>LANDING_ABOVE),3,next_phase))
        label_at[:,0]=torch.where((phase>=2)&(orig<2),elapsed,label_at[:,0]);label_at[:,1]=torch.where((phase==3)&(orig!=3),elapsed,label_at[:,1])

        clock=elapsed if script is None else max(0.,elapsed-crouch['T']+crouch['clock'])
        context=torch.stack([torch.full_like(ready,min(clock,2.)*.5),(phase==1).float(),(phase==2).float(),(phase==3).float()],dim=1)
        gravity=T['xmat'][:,env.cpu.base,2,:]

        angle=(torch.rand_like(gravity)*2.-1.)*(np.pi/180.)
        gravity=torch.nn.functional.normalize(gravity+torch.linalg.cross(angle,gravity),dim=-1)
        frame=torch.cat([q+.003*torch.randn_like(q),v*.08+.005*torch.randn_like(v),gravity,.2*sensor[:,3:]+.01*torch.randn_like(sensor[:,3:]),(sensor[:,:3]/15).clamp(-3,3),context,last],-1)
        if ffc and ffc.get('blind'):

            ground=(phase<=1)[:,None];rest=torch.tensor([0.,0.,9.81/15.],device='cuda')
            frame[:,[12,15,18,21]]=torch.where(ground,0.,frame[:,[12,15,18,21]]);frame[:,30:33]=torch.where(ground,rest,frame[:,30:33])
        if first:hist=frame[:,None,:].expand(-1,5,-1).contiguous()
        else:hist=torch.cat([hist[:,1:,:],frame[:,None,:]],1)
        return hist.reshape(n,-1)
    for t in range(STEPS):
        o=observation(t==0);mu=net.act(o);p=phase.long()


        noise=torch.where((p==3)[:,None],held,torch.randn_like(mu))
        a=mu+noise*net.spread(o).exp() if learn else mu
        u=a.tanh();active=T['s'][:,14]<.5
        scripted=script is not None and elapsed<crouch['T']
        if hold is not None:frozen=landed_for>=hold
        if learn:
            truths[t]=truth(t)
            obsbuf[t]=o;acts[t]=a;values[t]=net.value(o,env.priv,truths[t]);lps[t]=net.logp(a,mu,o);live[t]=active


            mine[t]=active&(not scripted)&~frozen
        mix=min(1.,elapsed/.50);mix=mix*mix*(3-2*mix)
        target=T['current'].reshape(n,4,3);was=target[:,:,1:].clone();standing=target.clone() if hold is not None else None
        target[:,:,0]=env.start_pose[:,:,0]*(1.-mix)
        pair=u.reshape(n,2,2).repeat_interleave(2,dim=1)

        ground=torch.stack([.78+1.4*pair[:,:,0],-1.645+.805*pair[:,:,1]],dim=-1)


        aerial=table[p][:,None,:]+.32*pair+.68*pair**3
        target[:,:,1:]=torch.where((p<=1)[:,None,None],ground,aerial)
        if ffc and ffc.get('torque',True):


            pushing=(p<=1)&(not scripted);tau=elapsed-crouch['T'];two=lambda x:x.repeat_interleave(2,dim=-1)
            knee=two(torch.where(tau>=ff_two('knee_from'),ff_two('knee'),torch.zeros(2,device='cuda')))[None]+pair[:,:,1]
            thigh=two(torch.where(tau<ff_two('thigh_switch'),ff_two('thigh_early'),ff_two('thigh_late')))[None]+ffc['thigh_gain']*pair[:,:,0]
            mode=T['ffmode'].view(n,4,3);value=T['ff'].view(n,4,3)
            mode[:,:,1]=torch.where(pushing,2.,0.)[:,None];mode[:,:,2]=torch.where(pushing,1.,0.)[:,None]
            value[:,:,1]=thigh.clamp(-27.5,27.5);value[:,:,2]=knee.clamp(0.,1.)
            target[:,:,1:]=torch.where(pushing[:,None,None],table[2][None,None,:],target[:,:,1:])
        if scripted:target[:,:,1],target[:,:,2]=script.command(elapsed)
        elif fold is not None and not (ffc and ffc.get('torque',True)):

            slow=(p<=1)[:,None]
            target[:,:,1]=torch.where(slow,torch.minimum(target[:,:,1],was[:,:,0]+fold),target[:,:,1])
            target[:,:,2]=torch.where(slow,torch.maximum(target[:,:,2],was[:,:,1]-fold),target[:,:,2])
        target[:,:,1]=torch.minimum(torch.maximum(target[:,:,1],thigh_min),thigh_max)
        target[:,:,2].clamp_(crouch.get('knee_min',-2.45) if crouch else -2.45,-.84)
        if hold is not None and smooth:


            if mean is None:mean=target.clone()
            fresh=(p==3)&~frozen
            mean=torch.where((fresh&(landed_for<=0.))[:,None,None],target,torch.where(fresh[:,None,None],mean+(land or smooth)*(target-mean),mean))
            standing=torch.where((frozen&~was_frozen)[:,None,None],mean,standing);was_frozen=frozen
            if land:target.copy_(torch.where(fresh[:,None,None],mean,target))
        if hold is not None:target.copy_(torch.where(frozen[:,None,None],standing,target))
        if hold is not None and smooth:
            counted=(fresh&(landed_for>0.)&active).float();du=u[:,0]-last[:,0]
            land_n+=counted;land_du2+=counted*du.square();land_flip+=counted*(du.abs()>1.).float()
            land_dc=torch.maximum(land_dc,counted*(target[:,0,1]-was[:,0,0]).abs())
        before=T['s'][:,20].clone()

        period=jitter.uniform(.030,.036) if jitter.random()<.01 else jitter.uniform(.020,.023)
        if long_at is not None:

            period=jitter.uniform(.020,.023)
            if t==long_at[0]:
                period=long_at[1]
                at_long=[float((phase==j).float().mean()) for j in range(4)]+[float((T['s'][:,1]>0).float().mean())]
        if period>.025:longs.append([t,round(period*1000.,1)])
        time_residual+=period;sub=round(time_residual/DT);time_residual-=sub*DT
        for _ in range(sub):
            wp.capture_launch(env.graph);acc_wait-=1
            if acc_wait<=0:
                acc_wait=int(sampler.integers(ACC_STEPS[0],ACC_STEPS[1]+1))
                air=(contacts[:,:4].sum(1)==0).float()
                acc_held=T['sensordata'][:,:3]+torch.randn(n,3,device='cuda')*(env.acc_ground[:,None]+(air*env.acc_air)[:,None]*acc_air)
            acc_frames[acc_at]=acc_held;acc_at=(acc_at+1)%ACC_FRAMES
        elapsed+=sub*DT
        landed_for=torch.where(phase==3,landed_for+sub*DT,landed_for)


        if learn:
            charged=active&(not scripted)&~frozen
            rewards[t]=torch.where(active,T['s'][:,20]-before-torch.where(charged,.015*(u-last).square().sum(-1)+.002*(u-2*last+prev).square().sum(-1),0.),0.)
        prev,last=last,u
    faults=wp.to_torch(env.faults)
    bad_stats=~torch.isfinite(T['s']).all(dim=1);bad_pose=~torch.isfinite(T['qpos']).all(dim=1)
    if ((faults!=0)|bad_stats|bad_pose).any().item():
        bits,counts=torch.unique(faults[faults!=0],return_counts=True)
        error=RuntimeError
        if bits.tolist()==[int(OverflowType.ITERATIONS)] and not (bad_stats|bad_pose).any().item():error=SolverIterationLimit
        raise error(f'invalid physics seed={seed}, flags={dict(zip(bits.tolist(),counts.tolist()))}, '
                    f'nonfinite_stats={bad_stats.sum().item()}, nonfinite_pose={bad_pose.sum().item()}, iterations={env.m.opt.iterations}')
    summary=summarize(T['s'].cpu().numpy())


    s=T['s'].cpu().numpy();at=label_at.cpu().numpy();land=(s[:,0]>0)&(s[:,1]>0)&(s[:,49]>0)
    with np.errstate(invalid='ignore'):
        summary.update(landed_with_flight=int(land.sum()),flight_label_missing=int((land&~(at[:,0]<=s[:,49])).sum()),
                       landing_label_early=int((land&(at[:,1]<s[:,49]-.02)).sum()),landing_label_missing=int((land&np.isnan(at[:,1])).sum()),
                       landing_label_after_touchdown_s=[round(float(x),4) for x in np.nanquantile((at[:,1]-s[:,49])[land&~np.isnan(at[:,1])],[.1,.5,.9])] if (land&~np.isnan(at[:,1])).any() else None)
    if hold is not None and smooth and (land_n>0).any():
        got=land_n>0;rms=(land_du2/land_n.clamp(min=1.)).sqrt()[got];quant=lambda x:[round(float(v),4) for v in torch.quantile(x,torch.tensor([.5,.9],device='cuda'))]


        summary.update(landing_u0_step_rms=quant(rms),landing_u0_steps_over_1=round(float(land_flip.sum()/land_n.sum()),5),
                       landing_thigh_cmd_step_max_rad=quant(land_dc[got]))

    summary['long_periods']=longs
    if long_at is not None:summary['at_long']=at_long
    if not learn:
        summary['joint_peaks']=[[round(x,3) for x in row] for row in T['peaks'].amax(0).cpu().tolist()]
        return summary


    rewards[STEPS-1]+=torch.where(T['s'][:,14]<.5,T['s'][:,40]-T['s'][:,48],0.)


    first=int(mine.any(1).float().argmax());weights=.985**torch.arange(STEPS-first,device='cuda',dtype=torch.float32)
    summary.update(return_mean=round(rewards.sum(0).mean().item(),4),return_discounted=round((rewards[first:]*weights[:,None]).sum(0).mean().item(),4))
    advantages=z(STEPS,n);carry=z(n);nextv=z(n);nextlive=torch.zeros(n,dtype=torch.bool,device='cuda')
    for t in reversed(range(STEPS)):
        carry=(rewards[t]+.985*nextv*nextlive-values[t]+.985*.95*carry*nextlive)*live[t]
        advantages[t]=carry;nextv=values[t];nextlive=live[t]
    return summary,(obsbuf,acts,lps,advantages,advantages+values,live,truths,mine)


def robust_collect(env,net,seed,goal,setting=None,learn=True,fold=None,crouch=None):


    notes=[]
    for attempt in range(3):
        trial=seed+7919*attempt
        try:
            return collect(env,net,trial,goal,setting,learn,fold,crouch),notes
        except SolverIterationLimit as exc:
            notes.append(str(exc))

            normal_limit,normal_graph=env.m.opt.iterations,env.graph
            try:
                env.m.opt.iterations=2*normal_limit
                with wp.ScopedCapture() as capture:env.advance()
                env.graph=capture.graph
                return collect(env,net,trial,goal,setting,learn,fold,crouch),notes
            except RuntimeError as again:
                if 'invalid physics' not in str(again):raise
                notes.append(str(again))
            finally:
                env.m.opt.iterations,env.graph=normal_limit,normal_graph
        except RuntimeError as exc:
            if 'invalid physics' not in str(exc):raise
            notes.append(str(exc))
    raise RuntimeError('three consecutive rollouts hit physics faults: '+' | '.join(notes))


def update(net,opt,buf,priv,state,train_actor=True):


    o,a,lp,adv,ret,mask,truth,mine=buf
    every=mask.flatten().nonzero().flatten();ids=mine.flatten().nonzero().flatten();n=o.shape[1]
    o=o.flatten(0,1);a=a.flatten(0,1);lp=lp.flatten();ret=ret.flatten();adv=adv.flatten();truth=truth.flatten(0,1)
    selected=adv[ids];adv=(adv-selected.mean())/(selected.std()+1e-8)
    actor_params=net.policy_parameters();critic_params=list(net.critic.parameters())
    value_error=torch.zeros((),device='cuda');batches=0
    for sub in every[torch.randperm(len(every),device='cuda')].split(4096):
        value_loss=(net.value(o[sub],priv[sub%n],truth[sub])-ret[sub]).square().mean()
        opt['critic'].zero_grad(set_to_none=True);value_loss.backward()
        nn.utils.clip_grad_norm_(critic_params,1.,error_if_nonfinite=True);opt['critic'].step()
        value_error+=value_loss.detach();batches+=1
    kls=[];clips=[];steps=0;planned=0;stopped=False
    caps=bool(state.get('caps'));own=mine.flatten();noise=caps_noise() if caps else None;smooth_step=smooth_shake=None
    for group in opt['actor'].param_groups:group['lr']=state['actor_lr']
    for epoch in range(ACTOR_EPOCHS if train_actor else 0):

        order=ids[torch.randperm(len(ids),device='cuda')];size=min(ACTOR_BATCH,len(order))
        planned=ACTOR_EPOCHS*(len(order)//size)
        for sub in order[:len(order)//size*size].view(-1,size):
            ob=o[sub];mu=net.act(ob);logratio=net.logp(a[sub],mu,ob)-lp[sub];ratio=logratio.exp()
            loss=-torch.minimum(ratio*adv[sub],ratio.clamp(.8,1.2)*adv[sub]).mean()-.003*net.logstd.sum()
            if net.ff:loss=loss-.003*net.logstd_push.sum()


            aerial=(ob[:,199]>.5)|(ob[:,200]>.5)
            loss=loss+((mu.abs()-BOUND).clamp(min=0.).square().sum(-1)*aerial).mean()
            if caps:


                landing=ob[:,200]>.5;nxt=sub+n;inside=nxt<len(own);nxt=nxt.clamp(max=len(own)-1);ob2=o[nxt]
                pair=(landing&inside&own[nxt]&(ob2[:,200]>.5)).float();here=offset_of(mu);landing=landing.float()
                smooth_step=((here-offset_of(net.act(ob2))).square().sum(-1)*pair).sum()/pair.sum().clamp(min=1.)
                smooth_shake=((here-offset_of(net.act(ob+noise*torch.randn_like(ob)))).square().sum(-1)*landing).sum()/landing.sum().clamp(min=1.)
                loss=loss+CAPS_T*smooth_step+CAPS_S*smooth_shake
            with torch.no_grad():
                kls.append(((ratio-1.)-logratio).mean().item());clips.append(((ratio-1.).abs()>.2).float().mean().item())

            if kls[-1]>1.5*KL_TARGET:
                stopped=True;break
            opt['actor'].zero_grad(set_to_none=True);loss.backward()
            nn.utils.clip_grad_norm_(actor_params,1.,error_if_nonfinite=True);opt['actor'].step();steps+=1
            with torch.no_grad():
                net.logstd.clamp_(state.get('logstd_min',BOARD_LOGSTD_MIN if 'board' in state else LOGSTD_MIN),LOGSTD_MAX)
                if net.ff:net.logstd_push.clamp_(state.get('logstd_min',LOGSTD_MIN),LOGSTD_MAX)
        else:continue
        break
    if kls:


        if stopped and steps<.6*planned:state['actor_lr']=max(ACTOR_LR[0],state['actor_lr']/1.5)
        elif not stopped and kls[-1]<.5*KL_TARGET:state['actor_lr']=min(ACTOR_LR[2],state['actor_lr']*1.2)
    info=dict(valid_steps=len(every),own_steps=len(ids),approx_kl=kls[-1] if kls else 0.,clip_fraction=clips[-1] if clips else 0.,policy_steps=steps,
              actor_lr=state['actor_lr'],value_loss=float(value_error/batches),std=[round(x,4) for x in net.logstd.exp().tolist()])
    if net.ff:info['std_push']=[round(x,4) for x in net.logstd_push.exp().tolist()]

    if smooth_step is not None:info.update(landing_step_rad=round(float(smooth_step.detach().sqrt()),4),landing_shake_rad=round(float(smooth_shake.detach().sqrt()),4))
    return info


def atomic(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=1));tmp.replace(path)


FLOOR_REACH={'floor=0.3':.4}


def judge(rows,level):


    n=rows['nominal']['n'];key=f'{level:.1f}'
    asked={name:cap for name,cap in FLOOR_REACH.items() if cap<level-1e-9}
    points={f'{k}={v}':rows[f'{k}={v}']['clean_at'][f"{asked[f'{k}={v}']:.1f}" if f'{k}={v}' in asked else key]/n for k,vals in GUIDE_SWEEP.items() for v in vals}
    worst=min(points,key=points.get)


    clock='takeoff_at_s' if rows['nominal'].get('takeoff_at_s') is not None else 'push_duration_s'
    t0=rows['nominal'][clock];t1=rows['strength_0.7'][clock]
    checks=dict(nominal_at_least_98pct=rows['nominal']['clean_at'][key]>=.98*n,
                every_single_parameter_at_least_90pct=points[worst]>=.9,
                weak_combination_no_head_first=rows['weak']['head_first']==0 and rows['weak']['nose_over45']<.01*n,
                weaker_drive_pushes_longer=bool(t0 is not None and t1 is not None and t1>t0))

    written={name:rows[name]['reached_at'][key]/n for name in points};low=min(written,key=written.get)
    return dict(level_m=level,passed=all(checks.values()),checks=checks,push_clock=clock,asked_at_m=asked,nominal=rows['nominal']['clean_at'][key]/n,
                worst_single_parameter=[worst,points[worst]],weak_combination=rows['weak']['clean_at'][key]/n,
                as_written=dict(nominal=rows['nominal']['reached_at'][key]/n,worst_single_parameter=[low,written[low]]),
                v5_criterion=dict(nominal=rows['nominal']['v5_clean_at'][key]/n,
                                  worst_single_parameter=min(([name,rows[name]['v5_clean_at'][key]/n] for name in points),key=lambda x:x[1])))


BOARD_RELAX={'floor=0.3':'horizontal takeoff speed at most 1.2 m/s, 1.30-1.38 needed'}


def judge_board(rows,level):

    n=rows['nominal']['n']
    points={f'{k}={v}':rows[f'{k}={v}']['board_clean']/n for k,vals in GUIDE_SWEEP.items() for v in vals if f'{k}={v}' not in BOARD_RELAX}
    worst=min(points,key=points.get)
    clock='takeoff_at_s' if rows['nominal'].get('takeoff_at_s') is not None else 'push_duration_s'
    t0=rows['nominal'][clock];t1=rows['strength_0.7'][clock]
    safe=lambda name:rows[name]['head_first']==0 and rows[name]['nose_over45']<.01*n
    checks=dict(nominal_at_least_98pct=rows['nominal']['board_clean']>=.98*n,
                every_single_parameter_at_least_90pct=points[worst]>=.9,
                weak_combination_no_head_first=safe('weak'),
                relaxed_cases_no_head_first=all(safe(name) for name in BOARD_RELAX),
                weaker_drive_pushes_longer=bool(t0 is not None and t1 is not None and t1>t0))
    return dict(level_m=level,passed=all(checks.values()),checks=checks,push_clock=clock,relaxed=dict(BOARD_RELAX),nominal=rows['nominal']['board_clean']/n,
                worst_single_parameter=[worst,points[worst]],weak_combination=rows['weak']['board_clean']/n,
                relaxed_cases={name:dict(board_clean=rows[name]['board_clean']/n,head_first=rows[name]['head_first'],nose_over45=rows[name]['nose_over45'],falls=rows[name]['falls']) for name in BOARD_RELAX},
                touched={name:rows[name]['board_touch'] for name in ('nominal','weak',worst)})


def evaluate(ev,net,seed,goal,out,i,full,fold=None,crouch=None,board=None,clear=BOARD_NOMINAL,real=False):


    cases=list(QUICK)+([REAL_LIKE] if real else [])
    if full:
        cases=[('nominal',{}),('weak',WEAK),('weak_all_worst',dict(mu=.42,extra=.4,speed=.8,delay=14)),('head_kg=1.0',{'head_kg':1.})]
        cases+=[(f'{k}={v}',{k:v}) for k,vals in GUIDE_SWEEP.items() for v in vals]
        cases.append(('strength_0.7',{'strength':.7}))
        if real:cases.append(REAL_LIKE)
    notes=[];seeds=SWEEP_SEEDS if full else PANEL_SEEDS
    if board is not None:

        levels=BOARD_LEVELS if full else (board,)

        c=BOARD_NOMINAL if full else clear
        by_level={f'{h:.3f}':sweep(ev,net,seed,goal,[(name,dict(setting,board=h,clearance=c)) for name,setting in cases],seeds,fold,crouch,notes) for h in levels}
        record=dict(iteration=i,goal=goal,board_m=board,board_clearance_m=c,fold_step=fold,crouch=crouch,seed=seed,seeds_per_case=seeds,episodes_per_case=ev.n*seeds,
                    cases=by_level[f'{levels[-1] if full else board:.3f}'],board_levels=by_level if full else None,physics_notes=notes,
                    success='the four feet and the knees over the board without touching it, both pairs first down beyond it, standing still within '
                            f'{SETTLE_TIME:g} s of the first touchdown and until {STILL_UNTIL:g} s after it, no more than {SECOND_FLIGHT:g} s without a foot on the floor after it')
        if full:
            record['gate_one']=[judge_board(by_level[f'{h:.3f}'],h) for h in levels]
            record['highest_level_passed_m']=max([g['level_m'] for g in record['gate_one'] if g['passed']],default=None)
        atomic(out/(f'holdout_{i:05}.json' if full else f'gate_{i:05}.json'),record)
        return record
    rows=sweep(ev,net,seed,goal,cases,seeds,fold,crouch,notes)
    record=dict(iteration=i,goal=goal,fold_step=fold,crouch=crouch,seed=seed,seeds_per_case=seeds,episodes_per_case=ev.n*seeds,cases=rows,physics_notes=notes,
                success=f'distance reached, standing still within {SETTLE_TIME:g} s of the first touchdown and until {STILL_UNTIL:g} s after it, no more than {SECOND_FLIGHT:g} s '
                        f'without a foot on the floor after it')
    if full:
        record['gate_one']=[judge(rows,d) for d in THRESHOLDS]
        record['highest_level_passed_m']=max([g['level_m'] for g in record['gate_one'] if g['passed']],default=None)
    atomic(out/(f'holdout_{i:05}.json' if full else f'gate_{i:05}.json'),record)
    return record


def sweep(ev,net,seed,goal,cases,seeds,fold,crouch,notes):
    rows={}
    for name,setting in cases:
        tables=[];peaks=[];summaries=[]
        for k in range(seeds):
            row,faults=robust_collect(ev,net,seed+k,goal,setting,False,fold,crouch);notes+=faults
            tables.append(ev.T['s'].cpu().numpy().copy());peaks.append(row['joint_peaks']);summaries.append(row)
        rows[name]=summarize(np.concatenate(tables));rows[name]['joint_peaks']=np.max(peaks,axis=0).round(3).tolist()


        if summaries and summaries[0].get('landed_with_flight') is not None:
            for key in ('landed_with_flight','flight_label_missing','landing_label_early','landing_label_missing'):rows[name][key]=sum(r[key] for r in summaries)
            after=[r['landing_label_after_touchdown_s'] for r in summaries if r.get('landing_label_after_touchdown_s')]
            rows[name]['landing_label_after_touchdown_s']=[round(float(np.mean([a[j] for a in after])),4) for j in range(3)] if after else None
        for key in ('landing_u0_step_rms','landing_thigh_cmd_step_max_rad'):
            got=[r[key] for r in summaries if r.get(key)]
            if got:rows[name][key]=[round(float(np.mean([g[j] for g in got])),4) for j in range(2)]
        got=[r['landing_u0_steps_over_1'] for r in summaries if r.get('landing_u0_steps_over_1') is not None]
        if got:rows[name]['landing_u0_steps_over_1']=round(float(np.mean(got)),5)
    return rows


def run(args):
    out=RUN/args.output;out.mkdir(exist_ok=True);lock=(out/'train.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.manual_seed(args.seed);torch.set_num_threads(1)
    check_calibration()
    ck=out/'latest.pt'


    ffstage=bool(((torch.load(ck,map_location='cuda',weights_only=False)['state'].get('crouch') or {}).get('ff') or {}).get('torque')) if ck.exists() else bool(args.ff)
    net=Policy(ffstage).cuda()
    opt=dict(actor=torch.optim.Adam(net.policy_parameters(),lr=ACTOR_LR[1]),critic=torch.optim.Adam(net.critic.parameters(),lr=.0005))
    state=dict(i=0,elapsed=0.,episodes=0,goal=GOAL_START,streak=0,last_holdout=0,finished=False,actor_lr=ACTOR_LR[1],fold=FOLD_END,crouch=CROUCH)
    if ck.exists():
        saved=torch.load(ck,map_location='cuda',weights_only=False)
        net.load_state_dict(saved['net']);state.update(saved['state'])
        if 'fold' not in saved['state']:state['fold']=None
        if 'crouch' not in saved['state']:state['crouch']=None
        elif state['crouch'] is not None:
            kept=state['crouch'].get('ff');now=dict(CROUCH,ff=FF if kept.get('torque') else BLIND) if kept else CROUCH
            if state['crouch']!=now:print(f"Scripted crouch changed from {state['crouch']} to {now}",flush=True);state['crouch']=dict(now)
        for k in opt:opt[k].load_state_dict(saved['opt'][k])
        print(f"Resuming at iteration {state['i']}, goal {state['goal']} m, fold step {state['fold']}, scripted crouch {state['crouch']}",flush=True)
    else:

        net.logstd.data.fill_(math.log(args.init_std))
        if args.warm_start:
            parent=torch.load(args.warm_start,map_location='cuda',weights_only=False)
            parent=parent.get('net',parent)
            if 'push.weight' in parent:
                net.load_state_dict(parent,strict=True)
            else:
                net.actor.load_state_dict({k.split('.',1)[1]:v for k,v in parent.items() if k.startswith('actor.')})
        elif not args.scratch:
            raise ValueError('Choose --warm-start or --scratch')
        if args.far:


            state.update(drive=1,goal_end=.85,finish_level=.8,stances='1202',panel_real=True,caps=True,logstd_min=FAR_LOGSTD_MIN)
        if args.ff:


            state.update(drive=1,goal=(.30 if args.scratch else .8),goal_end=1.,finish_level=.8,stances='family',panel_real=True,caps=True,logstd_min=FAR_LOGSTD_MIN,crouch=dict(CROUCH,ff=FF))
        if args.warm_start and 'push.weight' in parent:
            state['goal']=args.parent_goal
        if args.blind:


            state.update(drive=1,goal=.8,goal_end=.9,finish_level=.8,stances='1203',panel_real=True,caps=True,logstd_min=FAR_LOGSTD_MIN,crouch=dict(CROUCH,ff=BLIND))
        atomic(out/'start.json',dict(scratch=args.scratch,initial_goal=state['goal'],warm_start=str(args.warm_start) if args.warm_start else None,fold_step=state['fold'],crouch=state['crouch'],init_std=args.init_std,critic_warmup=args.critic_warmup,worlds=args.worlds,seed=args.seed,
                                    stage={k:state[k] for k in ('drive','goal_end','finish_level','stances','panel_real','caps','logstd_min') if k in state}))
    if args.board and 'board' not in state:


        state.update(board=args.board,clear=BOARD_CLEAR_START,goal=BOARD_GOAL,streak=0,low=0,finished=False,last_holdout=state['i'],elapsed=0.)


        net.logstd.data.fill_(math.log(args.init_std))
        print(f"Stage C from iteration {state['i']}: board {args.board} m, goal {BOARD_GOAL} m, exploration std {args.init_std}",flush=True)
    board_mode='board' in state


    if state.get('stances')=='1202':
        jump_env.use_stances_1202();GUIDE_SWEEP['stance']=list(range(len(STANCE)))
    if state.get('stances')=='1203':
        jump_env.use_stances_1203();GUIDE_SWEEP['stance']=list(range(len(STANCE)))
    if state.get('stances')=='aligned':
        jump_env.use_stances_aligned();GUIDE_SWEEP['stance']=list(range(len(STANCE)))
    if state.get('stances')=='family':
        jump_env.use_stances_family();GUIDE_SWEEP['stance']=list(range(0,len(STANCE),4))
    goal_end=state.get('goal_end',GOAL_END);real=bool(state.get('panel_real'))
    if state['finished']:
        print('Gate one already passed at the final distance; nothing to train.',flush=True);return
    weight=state.get('dist_weight',3.)
    drive=state.get('drive',0);check_calibration(drive)
    env=Batch(args.worlds,board=board_mode,dist_weight=weight,drive=drive);ev=Batch(args.eval_worlds,board=board_mode,dist_weight=weight,drive=drive)
    start=time.monotonic();base_elapsed=state['elapsed'];budget=args.hours*3600
    def clock():return base_elapsed+time.monotonic()-start
    def save(path=ck):
        state['elapsed']=clock();tmp=path.with_suffix('.tmp')
        torch.save(dict(net=net.state_dict(),opt={k:v.state_dict() for k,v in opt.items()},state=state),tmp);tmp.replace(path)
    def holdout():
        i=state['i'];save(out/f'segment_{i:05}.pt')
        record=evaluate(ev,net,args.seed+94000000+i,state['goal'],out,i,True,state['fold'],state['crouch'],state.get('board'),real=real);state['last_holdout']=i
        last=BOARD_LEVELS[-1] if board_mode else state.get('finish_level',GOAL_END)
        final=next(g for g in record['gate_one'] if abs(g['level_m']-last)<1e-9)
        print(f"holdout {i}: highest level passing gate one = {record['highest_level_passed_m']} m; at {last} m {final['checks']}",flush=True)
        if final['passed']:state['finished']=True
        save()
    while clock()<budget and not state['finished'] and (not args.iterations or state['i']<args.iterations):
        began=time.monotonic();i=state['i'];goal=state['goal'];fold=state['fold']
        if board_mode:env.board_h=ev.board_h=state['board'];env.board_c=ev.board_c=state.get('clear',BOARD_NOMINAL)
        (summary,buf),notes=robust_collect(env,net,args.seed+10007*i,goal,fold=fold,crouch=state['crouch'])

        if fold is not None and fold>FOLD_END and i>=args.critic_warmup and summary['falls']<=FOLD_HEALTH['falls']*env.n and summary['no_flight']<=FOLD_HEALTH['no_flight']*env.n and summary['success']>=FOLD_HEALTH['success']*env.n:
            state['fold']=max(FOLD_END,fold*FOLD_SHRINK)
        info=update(net,opt,buf,env.priv,state,train_actor=i>=args.critic_warmup and i>=args.hold_actor_until);del buf
        torch.cuda.synchronize();torch.cuda.empty_cache()
        state['i']=i=i+1;state['episodes']+=env.n
        seconds=time.monotonic()-began
        stat=dict(iteration=i,elapsed=clock(),goal=goal,board_m=state.get('board'),board_clear_m=state.get('clear'),fold_step=fold,iteration_seconds=round(seconds,3),steps_s=round(info['valid_steps']/seconds),
                  episodes=state['episodes'],train=summary,update=info,physics_notes=notes)
        save();atomic(out/'status.json',stat)
        with (out/'history.jsonl').open('a') as f:print(json.dumps(stat),file=f)
        if i%10==0 or i==1:
            print(f"iter {i} goal {goal:.2f}{' board '+format(state['board'],'.3f')+' at '+format(state.get('clear',BOARD_NOMINAL),'.2f') if board_mode else ''} success {summary['success']}/{summary['n']} falls {summary['falls']} "
                  f"dist p50 {summary['distance_m'][1] if summary['distance_m'] else None} kl {info['approx_kl']:.4f} lr {info['actor_lr']:.1e} std {info['std']} fold {fold if fold is None else round(fold,4)} {seconds:.1f}s",flush=True)
        if i==1 or i%args.gate_every==0:
            torch.save(net.state_dict(),out/f'policy_{i:05}.pt')
            record=evaluate(ev,net,args.seed+600000,goal,out,i,False,state['fold'],state['crouch'],state.get('board'),state.get('clear',BOARD_NOMINAL),real=real)
            rate=record['cases']['nominal']['success']/record['episodes_per_case']
            if board_mode:


                rate=record['cases']['nominal']['board_clean']/record['episodes_per_case'];h=state['board'];c=state.get('clear',BOARD_NOMINAL)
                state['streak']=state['streak']+1 if rate>BOARD_RAISE else 0
                state['low']=state.get('low',0)+1 if rate<BOARD_LOWER else 0
                if c<BOARD_NOMINAL-1e-9:

                    if state['streak']>=2:
                        state['clear']=round(min(BOARD_NOMINAL,c+BOARD_CLEAR_STEP),3);state['streak']=0
                        print(f"iter {i}: nominal clears {rate:.1%} of the board {c:.2f} m ahead on two consecutive panels; board moved to {state['clear']:.2f} m",flush=True)
                    elif state['low']>=2 and c>BOARD_CLEAR_START+1e-9:
                        state['clear']=round(max(BOARD_CLEAR_START,c-BOARD_CLEAR_STEP),3);state['low']=0
                        print(f"iter {i}: nominal clears {rate:.1%} of the board {c:.2f} m ahead on two consecutive panels; board moved back to {state['clear']:.2f} m",flush=True)
                elif state['streak']>=2 and h<BOARD_END-1e-9:
                    state['board']=round(min(BOARD_END,h+BOARD_STEP),3);state['streak']=0
                    print(f"iter {i}: nominal clears {rate:.1%} of the {h:.3f} m board on two consecutive panels; board raised to {state['board']:.3f} m",flush=True)
                elif state['low']>=2 and h>BOARD_START+1e-9:
                    state['board']=round(max(BOARD_START,h-BOARD_STEP),3);state['low']=0
                    print(f"iter {i}: nominal clears {rate:.1%} of the {h:.3f} m board on two consecutive panels; board lowered to {state['board']:.3f} m",flush=True)
                save()


                if i%args.holdout_every==0 and state['board']>=BOARD_LEVELS[0]-BOARD_STEP-1e-9:holdout()
                continue

            launch={k:(record['cases']['nominal'].get(k) or [9.]*3)[1] for k in LAUNCH_LIMITS}
            over={k:v for k,v in launch.items() if v>LAUNCH_LIMITS[k]}

            if state['fold'] is not None and state['fold']>FOLD_END+1e-9:over['fold_step']=round(state['fold'],4)
            state['streak']=state['streak']+1 if rate>=.95 and not over else 0
            if rate>=.95 and over and goal<goal_end-1e-9:
                print(f"iter {i}: nominal {rate:.1%} at {goal:.2f} m, goal held: before the push {over} (limits {LAUNCH_LIMITS})",flush=True)
            if state['streak']>=2 and goal<goal_end-1e-9:
                state['goal']=round(goal+GOAL_STEP,2);state['streak']=0
                print(f"iter {i}: nominal {rate:.1%} at {goal:.2f} m on two consecutive panels with a launch within {LAUNCH_LIMITS}; goal raised to {state['goal']:.2f} m",flush=True)
            save()
        if i%args.holdout_every==0:holdout()
    if state['last_holdout']!=state['i']:holdout()
    print(f"Stopped at iteration {state['i']} after {clock()/3600:.2f} h; finished={state['finished']}",flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--worlds',type=int,required=True);ap.add_argument('--eval-worlds',type=int,default=500)
    ap.add_argument('--output',required=True);ap.add_argument('--warm-start',type=Path,help='checkpoint whose actor starts a new run')
    ap.add_argument('--hours',type=float,default=12.,help='total training budget of this output directory')
    ap.add_argument('--seed',type=int,default=911129);ap.add_argument('--init-std',type=float,default=.12)
    ap.add_argument('--critic-warmup',type=int,default=30,help='first iterations that fit only the value function')
    ap.add_argument('--hold-actor-until',type=int,default=0,help='iteration up to which only the value function is fitted: for a directory that resumes behind a changed environment')
    ap.add_argument('--gate-every',type=int,default=40);ap.add_argument('--holdout-every',type=int,default=1000)
    ap.add_argument('--iterations',type=int,default=0,help='stop after this many iterations (tests)')
    ap.add_argument('--board',type=float,default=0.,help='stage C: board height to start from, in a directory whose latest.pt comes from stage B')
    ap.add_argument('--far',action='store_true',help='a new directory starts as stage_far_v1 did: drive 1, deep crouch, goal ladder to 0.85 m')
    ap.add_argument('--ff',action='store_true',help='a new directory starts as stage_ff_v1: as --far, with the push commanded as torque (FF)')
    ap.add_argument('--blind',action='store_true',help='a new directory starts as stage_blind_v1: as --far, the policy without accelerometer and hip speeds during the push (BLIND)')
    ap.add_argument('--parent-goal',type=float,default=.85)
    ap.add_argument('--scratch',action='store_true')
    args=ap.parse_args();wp.init();wp.set_device('cuda:0');stream=torch.cuda.Stream()
    with torch.cuda.stream(stream),wp.ScopedStream(wp.stream_from_torch(stream)):run(args)
