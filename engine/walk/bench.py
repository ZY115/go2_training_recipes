import numpy as np
import hashlib
import sim
class Impact:
    def __init__(self,window=(0.,5.6)):self.data=[];self.start=None;self.window=window
    def append(self,sample):
        t,x,*a=sample
        if self.start is not None and self.start+self.window[0]<=t<self.start+self.window[1]:self.data.append(np.linalg.norm(a))

def run(job, *, turn_at=None, restart_at=None, telemetry=None, actor_wrapper=None):
    seed,mu,approach,terrain,rise,speed,step,pause,turn,arm=job
    down=terrain=='down'
    key=(False,down,12,mu)
    model,_=sim.ev.scene(rise,.27,12,1.1,True,1.,down,mu,mu,mu,False)
    sim.ev.configure_mujoco(model,sim.cfg)
    sim.models[key]=model
    sim.actor=actor_wrapper()
    cue_x=.9+.27*(step-1)
    cue=axis=start_xy=origin=last=None
    drift=0.
    points={}
    fingerprint=None
    after_angle=None
    hold=4. if pause else 0.
    pulse_start=hold if turn_at is None else turn_at
    restart=(hold+1 if pause else 0.) if restart_at is None else restart_at
    readout=max(pulse_start+1,restart)
    impact=Impact((0.,21.))
    def observe(m,d,c):
        nonlocal cue,axis,start_xy,origin,last,drift,fingerprint,after_angle
        if d.time<2:return
        c[:]=[speed,0,0]
        if cue is None:
            if d.qpos[0]<cue_x:return
            cue=float(d.time)
            impact.start=cue
            start_xy=d.qpos[:2].copy()
            axis=d.xmat[m.body('base').id].reshape(3,3)[:2,0].copy()
            axis/=np.linalg.norm(axis)
            fingerprint=hashlib.sha256(d.qpos.tobytes()+d.qvel.tobytes()).hexdigest()
        t=round(d.time-cue,4)
        c[0]=0 if t<restart else speed
        if t<pulse_start and t<restart:
            drift=max(drift,float(np.linalg.norm(d.qpos[:2]-start_xy)))
        if pulse_start<=t<pulse_start+1:
            c[2]=np.radians(turn)
        if telemetry is not None:
            telemetry(m,d,c,t)
        if t>=readout:
            if origin is None:
                origin=d.qpos[:2].copy()
                front=d.xmat[m.body('base').id].reshape(3,3)[:2,0]
                after_angle=float(np.degrees(np.arctan2(axis[0]*front[1]-axis[1]*front[0],axis@front)))
            delta=d.qpos[:2]-origin
            xy=np.array([axis@delta,axis[0]*delta[1]-axis[1]*delta[0]])
            if last is not None:
                tt,old=last
                for cm in (27,50):
                    distance=cm/100.
                    if str(cm) not in points and old[0]<distance<=xy[0]:
                        w=(distance-old[0])/(xy[0]-old[0])
                        side=old[1]+w*(xy[1]-old[1])
                        points[str(cm)]=dict(angle=float(np.degrees(np.arctan2(side,distance))),seconds=float(tt+w*(t-tt)-readout))
            last=t,xy
    try:
        r=sim.trial(terrain,0,speed,seed,mu,steps=12,approach=approach,playback=(np.array([0]),np.array([[speed,0.,0.]]),80.),observe=observe,sensor=impact)
    finally:
        sim.models.pop(key,None)
        sim.actor.close()
    return dict(job=job,cue_time=cue,cue_signature=fingerprint,points=points,body_turn_deg=after_angle,stop_drift_m=drift if pause and cue is not None else None,
                radar_acceleration_p99=float(np.percentile(impact.data,99)) if impact.data else None,
                clean=r['finished'] and not any(r[k] for k in ('fallen','body_hit','radar_hit')),
                **{k:r[k] for k in ('finished','fallen','body_hit','radar_hit','calf_peak_nm','time_s','final_x','max_nose_up_deg')})
