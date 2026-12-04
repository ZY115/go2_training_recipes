from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from itertools import product
from unittest.mock import patch
import fcntl,json,math,os,time,traceback
import numpy as np
import bench,sim
from controller import Policy,initialize
D=Path(os.environ["WALK_OUTPUT"])
budget=float(os.environ.get("WALK_HOURS","3"))*3600
parent=(1.,1.)
off=(0.,0.)
def save(path, value):
 tmp=path.with_suffix('.tmp')
 tmp.write_text(json.dumps(value,ensure_ascii=False,allow_nan=False))
 tmp.replace(path)
class Progress:
 def emit(self,event,**fields):
  save(D/'status.json',dict(event=event,**fields))
def rollout(task):
 case,gains=task
 seed,mu,start,terrain,rise,speed,step,hold,yaw,angle,walls=case
 job=(seed,mu,start,terrain,rise,speed,step,bool(hold),angle,'shared')
 def wrap():return Policy(gains)
 original=sim.trial
 def setup(*args,**kw):
  if not walls:
   m=sim.models[(False,terrain=='down',12,mu)]
   for name in ('wall_-1','wall_1'):
    i=m.geom(name).id;m.geom_contype[i]=m.geom_conaffinity[i]=0
  return original(*args,**kw)
 origin=None
 late=[];last_distance=0
 def measure(m,d,c,t):
  nonlocal origin,last_distance
  if t<max(hold,yaw+1):return
  rot=d.xmat[m.body('base').id].reshape(3,3)
  if origin is None:

   origin=d.qpos[:2].copy()
  delta=d.qpos[:2]-origin
  distance=delta@axis
  if distance>=.25*(last_distance+1) and last_distance<6:
   last_distance+=1
   late.append(float(math.degrees(math.atan2(axis[0]*delta[1]-axis[1]*delta[0],distance))))
 axis=None
 def tele(m,d,c,t):
  nonlocal axis
  if axis is None:
   axis=d.xmat[m.body('base').id].reshape(3,3)[:2,0].copy();axis/=np.linalg.norm(axis)
  measure(m,d,c,t)
 with patch.object(sim,'trial',setup):
  row=bench.run(job,turn_at=yaw,restart_at=hold,actor_wrapper=wrap,telemetry=tele)
 return dict(row,late_angles=late,case=case,gains=gains)
def generate(seed,rng,terrain,rise,speed,angle,hold,walls,step):
 mu=float(rng.uniform(.42,.84));start=float(rng.uniform(.4,.7))
 yaw=max(0.,hold-int(seed%2==0))
 return (seed,mu,start,terrain,rise,speed,step,hold,yaw,angle,walls)
def twin(case):
 return (*case[:-2],0.,case[-1])
def score(row,straight):
 turn=row['case'][-2]
 def point(distance):
  a=row['points'].get(distance);b=straight['points'].get(distance)
  if not a or not b:return 45.
  return (abs(a['angle']-turn)+abs((a['angle']-b['angle'])-turn))/2
 local=.35*point('27')+.65*point('50')
 tail=row['late_angles']
 farther=np.mean([min(50.,abs(a-turn)) for a in tail[3:6]]) if len(tail)>=4 else 25.
 shock=row['radar_acceleration_p99']
 full=local+farther+48*int(not row['clean'])+12*int(row['fallen'] or row['radar_hit'])+.06*min(100.,shock if shock is not None else 100.)
 return float(local),float(full)
def validate(pool,state,io):
 arms=dict(frozen=parent,off=off,local=tuple(state['centers'][0]),balanced=tuple(state['centers'][1]))
 rng=np.random.default_rng(11622418)
 cases=[]
 for i in range(32):
  seed=76900000+i
  hold=float(rng.choice([4.,6.,7.5,9.]))
  for terrain,rise,speed,walls in [('down',.185,.2,False),('down',.185,.3,False),('down',.185,.4,False),('down',.185,.4,True),('up',.22,.3,True)]:
   base=generate(seed,rng,terrain,rise,speed,0.,hold,walls,(2,5)[i%2])
   for h,angle in product((0.,hold),(-5.,0.,5.)):
    cases.append((*base[:7],h,max(0.,h-int(i%2==0)),angle,walls))
 jobs=list(product(cases,dict.fromkeys(arms.values())))
 directory=D/f"holdout-generation-{state['generation']:04}"
 directory.mkdir(exist_ok=True)
 counts={w:dict(trials=0,clean=0,falls=0,radar_hits=0) for w in arms.values()}
 save(D/'holdout-design.json',dict(arms=arms,total=len(jobs),conditions=len(cases)))
 for i in range(0,len(jobs),24):
  path=directory/f'holdout-{i:04}.json'
  if not path.exists():save(path,list(pool.map(rollout,jobs[i:i+24])))
  for row in json.loads(path.read_text()):
   stat=counts[tuple(row['gains'])]
   stat['trials']+=1
   stat['clean']+=int(row['clean'])
   stat['falls']+=int(row['fallen'])
   stat['radar_hits']+=int(row['radar_hit'])
  io.emit('navigation_descent_steering_balance_long_running',stage='independent_validation',completed=min(i+24,len(jobs)),total=len(jobs))
 save(D/'results.json',dict(arms=arms,total=len(jobs),conditions=len(cases),fit_seconds=state['seconds'],holdout={name:counts[w] for name,w in arms.items()}))
def main():
 io=Progress()
 with open(D/'fit.lock','a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  io.DIR=D;io.state=dict(controller='navigation_descent_steering_balance_long',directory=str(D),pid=os.getpid())
  try:
   statefile=D/'checkpoint.json'
   save(D/'design.json',dict(fit_seconds=budget,init=parent,parameters='Two lateral correction multipliers gated only on observed downward pitch over 8 degrees. Interpolate early/late after yaw release. Yaw network and leg policy fixed.',control='Equal candidate perturbations and data per objective. Local-only travel accuracy vs accuracy plus long-distance route, clean finish, falls and shock. Include frozen candidate and zero lateral downhill feedback in disjoint-seed validation.',holdout='32 disjoint seeds, rolling and stopped, 0 and ±5 deg, open descent 0.2/0.3/0.4, walled descent 0.4, walled loaded 22cm ascent 0.3.'))
   state=json.loads(statefile.read_text()) if statefile.exists() else dict(generation=0,seconds=0.,centers=[parent,parent])
   with ProcessPoolExecutor(int(os.environ.get("WALK_WORKERS","6")),initializer=initialize) as pool:
    while state['seconds']<budget:
     t=time.monotonic();g=state['generation'];rng=np.random.default_rng(112211+g)
     io.emit('navigation_descent_steering_balance_long_running',stage='paired_fit',generation=g+1,learning_seconds=round(state['seconds']),budget_seconds=budget)
     cases=[]
     for i in range(4):
      seed=75400000+g*4+i
      speed=(.2,.3,.4,.4)[(i+g)%4]
      hold=float(rng.choice([4.,6.,7.5,9.])) if i%2 else 0.
      c=generate(seed,rng,'down',.185,speed,0.,hold,False,(2,5)[(i//2+g)%2])
      cases.extend([(*c[:-2],a,False) for a in (-5.,0.,5.)])
     shift=rng.choice([-1.,1.],2)*max(.045,.35/math.sqrt(1+g/18))
     proposals=[[tuple(np.clip(np.asarray(center)+shift*sign,0.,1.2)) for sign in (0,1,-1)] for center in state['centers']]
     jobs=list(product(cases,dict.fromkeys(w for group in proposals for w in group)))
     scores={}
     for j in range(0,len(jobs),12):
      scores.update(zip(jobs[j:j+12],pool.map(rollout,jobs[j:j+12])))
      io.emit('navigation_descent_steering_balance_long_running',stage='paired_fit',generation=g+1,generation_completed=min(j+12,len(jobs)),generation_total=len(jobs),learning_seconds=round(state['seconds']+time.monotonic()-t),budget_seconds=budget)
     values=[[float(np.mean([score(scores[c,w],scores[twin(c),w])[arm] for c in cases if c[-2]])) for w in group] for arm,group in enumerate(proposals)]
     centers=[group[int(np.argmin(v))] for group,v in zip(proposals,values)]
     save(D/f'update-{g:04}.json',dict(proposals=proposals,values=values,centers=centers,cases=cases))
     state=dict(generation=g+1,centers=centers,seconds=state['seconds']+time.monotonic()-t);save(statefile,state)
    validate(pool,state,io)
   io.emit('navigation_descent_steering_balance_long_ready_for_review',results_file=str(D/'results.json'))
  except Exception:
   io.emit('failed',error=traceback.format_exc());raise
if __name__=='__main__':main()
