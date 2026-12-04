from pathlib import Path
from tempfile import TemporaryDirectory
import gzip
import hashlib
import json
import os
import subprocess
import sys
import numpy as np

from recipes import JUMP, LAB, ROOT, WALK, WEIGHTS, export_jump, runtime

def main():
    os.environ['CUDA_VISIBLE_DEVICES']=''
    env=runtime()
    for path in env['PYTHONPATH'].split(os.pathsep)[::-1]:
        sys.path.insert(0,path)
    import controller
    import ev
    import torch
    import sim
    with TemporaryDirectory() as tmp:
        dest=Path(tmp)
        os.environ.update(WALK_OUTPUT=tmp,WALK_LIBRARY=str(dest/'warm.so'),WALK_ACTOR=str(WEIGHTS/'balance_base.onnx'))
        subprocess.run(['g++','-O2','-std=c++17','-shared','-fPIC','-I',str(WEIGHTS),str(WALK/'bridge.cpp'),'-o',os.environ['WALK_LIBRARY']],check=True)
        controller.initialize()
        dtype=np.dtype([('reset','<u4'),('obs','<f4',(450,)),('action','<f4',(12,))])
        with gzip.open(ROOT/'warm/reference/reference.bin.gz','rb') as f:
            frames=np.frombuffer(f.read(),dtype=dtype)
        actor=None
        worst=0.
        for f in frames:
            if f['reset']:
                if actor:actor.close()
                actor=controller.Policy((.458388569152569,.16336120694228945))
            value=actor.run(['actions'],{'obs':f['obs'][None,:]})[0]
            worst=max(worst,float(np.abs(value-f['action']).max()))
        actor.close()
        assert worst<.0001,worst
        print(f'Walk replay: {len(frames)} frames, worst action difference {worst:.8g}',flush=True)
        sys.path.insert(0,str(ROOT/'scratch'))
        from calibrate import header,STEPS
        (dest/'weights.hpp').write_text(header(np.zeros_like(STEPS)))
        subprocess.run(['g++','-std=c++17','-fsyntax-only','-I',tmp,str(WALK/'bridge.cpp')],check=True)
        m,_=ev.scene(.185,.27,12,1.1,True,1.,True)
        ev.configure_mujoco(m,sim.cfg)
        assert all(len(x)==12 for x in ev.get_joint_indices(m,sim.cfg['policy_joint_names']))
        sys.path.insert(0,str(JUMP))
        import train as jump
        jump.check_calibration(1)
        from physics import Sim
        Sim()
        jump.jump_env.use_stances_family()
        parent=torch.load(WEIGHTS/'far_07000.pt',map_location='cpu',weights_only=True)
        actor=jump.Policy(True)
        actor.actor.load_state_dict({k.removeprefix('actor.'):v for k,v in parent.items() if k.startswith('actor.')})
        assert actor.push.weight.count_nonzero()==0
        child=torch.load(WEIGHTS/'ff_02960.pt',map_location='cpu',weights_only=True)
        actor.load_state_dict(child)
        export_jump(WEIGHTS/'ff_02960.pt',dest/'jump_ff.f64')
        expected=json.loads((ROOT/'warm/reference/hashes.json').read_text())
        for name,digest in expected.items():
            path=dest/name if name=='jump_ff.f64' else WEIGHTS/name
            assert hashlib.sha256(path.read_bytes()).hexdigest()==digest,name
        print('Jump actor, dynamics calibration and deployment export verified.',flush=True)
        subprocess.run([sys.executable,str(ROOT/'verify_walk_config.py')],cwd=dest,env=env,check=True)

if __name__=='__main__':
    main()
