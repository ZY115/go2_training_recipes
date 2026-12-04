from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path
import json
import os
import subprocess
import numpy as np

from fit import D, generate, rollout, score, twin, save
from controller import initialize, Policy
import sim

SOURCE = Path(__file__).resolve().parents[1] / 'engine/walk'
STEPS = np.array([.32,.5,.5,.5,8,8,4,4,.08,.08,.08,.08,.3,.015,.015])
LIMITS = STEPS * 5

def header(parameters):
    yaw, support = parameters[:4], parameters[4:8]
    early, late = np.zeros((5,44,9)), np.zeros((5,44,9))
    for phase in range(5):
        for joint in range(3,12):
            if joint % 3:
                early[phase,0,joint-3] = parameters[7+joint%3] * (1-phase/5)
                late[phase,0,joint-3] = parameters[9+joint%3] * (1-phase/5)
    classifier = np.zeros(193)
    classifier[6] = parameters[12]
    arrays = dict(yaw=yaw,support=support,early=early,late=late,center=np.zeros(64),
                  scale=np.ones(64),freq=np.zeros(8192),offset=np.zeros(128),
                  weights=classifier,threshold=[0.],slow=parameters[13:])
    lines = ['#pragma once','#define GO2_SCRATCH_SPEED 1','namespace balance_weights {']
    for name, values in arrays.items():
        values=np.asarray(values).reshape(-1)
        entries=','.join(format(float(v),'.17g') for v in values) if np.any(values) else '0'
        lines.append(f'inline constexpr double {name}[{len(values)}] = {{{entries}}};')
    return '\n'.join([*lines,'}',''])

def flat(job):
    seed,axis,cmd=job
    sim.actor=Policy((1.,1.))
    try:
        row=sim.trial('flat',axis,cmd,seed,.65)
        return 80*abs((row['observed_mean'] or 0.)-cmd)+45*int(row['fallen'] or row['body_hit'])
    finally:
        sim.actor.close()

def cost(parameters, cases, flat_cases, directory):
    (directory/'weights.hpp').write_text(header(parameters))
    lib=directory/'search.so'
    subprocess.run(['g++','-O2','-shared','-fPIC','-std=c++17','-I',str(directory),
                    str(SOURCE/'bridge.cpp'),'-o',str(lib)],check=True)
    os.environ['WALK_LIBRARY']=str(lib)
    with ProcessPoolExecutor(int(os.environ.get('WALK_WORKERS','6')),initializer=initialize) as pool:
        rows=dict(zip(cases,pool.map(rollout,[(case,(1.,1.)) for case in cases])))
        flat_error=list(pool.map(flat,flat_cases))
    route_error=[score(rows[c],rows[twin(c)])[1] for c in cases if c[-2]]
    return float(np.mean(route_error)+np.mean(flat_error))

def main():
    directory=D/'residual_fit'
    directory.mkdir(exist_ok=True)
    checkpoint=directory/'state.json'
    state=json.loads(checkpoint.read_text()) if checkpoint.exists() else dict(iteration=0,parameters=[0.]*len(STEPS))
    for i in range(state['iteration'],32):
        rng=np.random.default_rng(20261204+i)
        cases=[]
        for j,(terrain,rise) in enumerate([('down',.185),('up',.22)]):
            base=generate(81000000+i*2+j,rng,terrain,rise,.3,0.,6.,True,(2,5)[i%2])
            cases.extend([(*base[:-2],a,base[-1]) for a in (-5.,0.,5.)])
        flat_cases=[(81010000+i,axis,cmd) for axis,cmd in product((0,1),(-.08,.08))]
        center=np.array(state['parameters'])
        delta=STEPS*rng.choice([-1.,1.],len(STEPS))/np.sqrt(1+i/8)
        candidates=[center,np.clip(center+delta,-LIMITS,LIMITS),np.clip(center-delta,-LIMITS,LIMITS)]
        losses=[cost(p,cases,flat_cases,directory) for p in candidates]
        state=dict(iteration=i+1,parameters=candidates[int(np.argmin(losses))].tolist(),losses=losses)
        save(checkpoint,state)
    (D/'weights.hpp').write_text(header(state['parameters']))

if __name__=='__main__':
    main()
