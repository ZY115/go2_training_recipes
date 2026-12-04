from pathlib import Path
import argparse
import fcntl
import importlib.util
import json
import os
import shutil
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
LAB=ROOT/'engine/go2_rl_lab'
WALK=ROOT/'engine/walk'
JUMP=ROOT/'engine/go2_jump/runs/forward_jump_20261129'
WEIGHTS=ROOT/'warm/weights'

def call(command, out, env):
    subprocess.run(list(map(str,command)),cwd=out,env=env,check=True)

def export_jump(checkpoint, destination):
    import numpy as np
    import torch
    checkpoint=torch.load(checkpoint,map_location='cpu',weights_only=True)
    state=checkpoint.get('net',checkpoint)
    keys=('actor.0.weight','actor.0.bias','actor.2.weight','actor.2.bias','push.weight','push.bias')
    shapes=((64,205),(64,),(4,64),(4,),(4,64),(4,))
    parts=[]
    for key, shape in zip(keys,shapes):
        data=state[key].detach().numpy()
        if data.shape!=shape or not np.isfinite(data).all():
            raise ValueError(f'Invalid tensor {key}')
        parts.append(data.reshape(-1))
    destination.write_bytes(np.concatenate(parts).astype('<f8').tobytes())

def runtime():
    env=os.environ.copy()
    env['GO2_USD_PATH']=str(LAB/'source/go2_rl_lab/go2_rl_lab/assets/usd/go2.usd')
    env.update(PYTHONUNBUFFERED='1',PYTHONDONTWRITEBYTECODE='1',
               RLDOG_STOP_PHASE_RADIUS='0.08',RLDOG_TRAIN_RADAR_PAIR_MARGIN='0.002',RLDOG_PAIRED_STOPS='1')
    paths=[LAB/'trainer',LAB/'source/go2_rl_lab',LAB/'source/rsl_rl',WALK]
    env['PYTHONPATH']=os.pathsep.join([*map(str,paths),*filter(None,env.get('PYTHONPATH','').split(os.pathsep))])
    for module in ('nvidia.cu13','nvidia.cuda_nvrtc'):
        try:
            spec=importlib.util.find_spec(module)
        except ModuleNotFoundError:
            continue
        for prefix in (spec.submodule_search_locations or ()) if spec else ():
            libs=Path(prefix)/'lib'
            if any(libs.glob('libnvrtc-builtins.so*')):
                env['LD_LIBRARY_PATH']=os.pathsep.join(filter(None,(str(libs),env.get('LD_LIBRARY_PATH'))))
                return env
    return env

def train_jump(args,mode,out,env):
    parent=WEIGHTS/('ff_02960.pt' if args.parent=='2960' else 'far_07000.pt')
    options=['--scratch'] if mode=='scratch' else ['--warm-start',parent]
    command=[sys.executable,JUMP/'train.py','--ff','--worlds',args.worlds or 24576,'--seed',911129,
             '--init-std',.08,'--critic-warmup',30,'--hours',args.hours,'--output',out,*options]
    if args.iterations:
        command+=['--iterations',args.iterations]
    call(command,out,env)
    export_jump(out/'latest.pt',out/'jump_ff.f64')

def train_base(out,env,args,parent=None):
    config=json.loads((WALK/'ppo.json').read_text())
    target=args.iterations or config['iterations']
    actor=out/'walk_ppo.onnx'
    if actor.exists():
        return actor
    experiment=out/'logs/rsl_rl/walk'
    previous=list(experiment.glob('*/model_*.pt'))
    checkpoint=max(previous,key=lambda p:int(p.stem.split('_')[1])) if previous else parent
    remaining=target
    if checkpoint:
        import torch
        entry=torch.load(checkpoint,map_location='cpu',weights_only=False)
        iteration=int(entry['iter'])
        origin=102685 if parent else 0
        remaining=max(1,target-(iteration-origin)) if previous else target
    command=[sys.executable,LAB/'trainer/train.py','--task','go2-stairs-spatial-friction','--physics','newton_mjwarp',
             '--viz','none','--num_envs',args.worlds or config['worlds'],'--max_iterations',remaining,
             '--seed',config['seed'],'--logger','tensorboard','--experiment_name','walk']
    if checkpoint:
        command+=['--resume','--checkpoint',checkpoint]
    call([*command,*config['overrides']],out,env)
    latest=max(experiment.glob('*/policy.onnx'),key=lambda p:p.stat().st_mtime_ns)
    shutil.copyfile(latest,actor)
    return actor

def train_walk(args,mode,out,env):
    base=WEIGHTS/'balance_base.onnx'
    if mode=='scratch' or args.parent=='four-hour':
        base=train_base(out,env,args,WEIGHTS/'four_hour.pt' if mode=='warm' else None)
    library=out/'balance.so'
    env.update(WALK_ACTOR=str(base),WALK_OUTPUT=str(out),WALK_LIBRARY=str(library),
               WALK_WORKERS=str(args.workers),WALK_HOURS=str(args.hours))
    weights=out/'weights.hpp'
    if mode=='scratch' or args.parent=='four-hour':
        call([sys.executable,ROOT/'scratch/calibrate.py'],out,env)
    else:
        shutil.copyfile(WEIGHTS/'weights.hpp',weights)
    call(['g++','-O2','-std=c++17','-fPIC','-shared','-I',out,WALK/'bridge.cpp','-o',library],out,env)
    call([sys.executable,WALK/'fit.py'],out,env)
    result=json.loads((out/'results.json').read_text())
    early,late=result['arms']['balanced']
    header=(WALK/'balance.hpp').read_text().replace('early=.458388569152569,double late=.16336120694228945',
                                                   f'early={early:.17g},double late={late:.17g}')
    (out/'balance.hpp').write_text(header)
    shutil.copyfile(base,out/'balance_base.onnx')

def main(mode):
    p=argparse.ArgumentParser(description=f'Go2 {mode}')
    p.add_argument('skill',choices=['walk','jump'])
    p.add_argument('--out',type=Path)
    p.add_argument('--resume',action='store_true')
    p.add_argument('--worlds',type=int)
    p.add_argument('--iterations',type=int)
    p.add_argument('--hours',type=float)
    p.add_argument('--workers',type=int,default=6)
    if mode=='warm':
        p.add_argument('--parent',choices=['balanced-base','four-hour','7000','2960'])
    args=p.parse_args()
    parent=getattr(args,'parent',None)
    if parent and ((args.skill=='walk')!=(parent in ('four-hour','balanced-base'))):
        p.error('Parent does not match skill')
    args.parent=parent or (('balanced-base' if args.skill=='walk' else '7000') if mode=='warm' else None)
    if args.hours is None:
        args.hours=3. if args.skill=='walk' else 12.
    if min(args.hours,args.workers)<=0 or any(v is not None and v<=0 for v in [args.worlds,args.iterations]):
        p.error('Budgets and parallelism must be positive')
    if args.parent=='balanced-base' and (args.iterations or args.worlds):
        p.error('The final balance fit uses --hours and --workers')
    out=(args.out or ROOT/'outputs'/mode/args.skill).resolve()
    out.mkdir(exist_ok=True,parents=True)
    with (out/'recipe.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spec=dict(mode=mode,skill=args.skill,parent=args.parent,worlds=args.worlds or (24576 if args.skill=='jump' else 4096))
        manifest=out/'recipe.json'
        if args.resume:
            if not manifest.exists() or json.loads(manifest.read_text())!=spec:
                p.error('--resume requires the same recipe and world count')
        else:
            if any(x.name!='recipe.lock' for x in out.iterdir()):
                p.error('Use a new output directory or --resume')
            temp=manifest.with_suffix('.tmp')
            temp.write_text(json.dumps(spec,indent=2))
            temp.replace(manifest)
        if hasattr(os,'sched_getaffinity'):
            allowed=os.sched_getaffinity(0)-{8,9}
            if not allowed:
                raise RuntimeError('No allowed CPU outside 8 and 9')
            os.sched_setaffinity(0,allowed)
        env=runtime()
        if args.skill=='jump':
            train_jump(args,mode,out,env)
        else:
            train_walk(args,mode,out,env)
