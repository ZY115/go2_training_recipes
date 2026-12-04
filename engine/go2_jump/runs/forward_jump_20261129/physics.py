from pathlib import Path
import json
import xml.etree.ElementTree as ET
import mujoco as mj
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PACK = ROOT.parent / 'go2_jump_training_pack_20261124'
RUN = Path(__file__).resolve().parent
DT = .002
STANCE = json.loads((PACK/'data/tables/real_stances.json').read_text())['stances']
JOINT = np.arange(12) % 3
STALL = np.choose(JOINT, [23.7, 23.7, 35.55])
SPEED = np.choose(JOINT, [30.1, 30.1, 20.07])
CAP = np.choose(JOINT, [20.,20.,24.])

class Sim:
    def __init__(self):
        tree = ET.parse(ROOT/'jump.xml')
        world=tree.find('worldbody')
        world.remove(world.find("body[@name='obstacle_body']"))
        base = tree.find(".//body[@name='base']")
        robot_urdf=ROOT.parent/'go2_rl_lab/source/go2_rl_lab/go2_rl_lab/assets/urdf/go2.urdf'
        imu_origin=ET.parse(robot_urdf).find(".//joint[@name='imu_joint']/origin")
        assert imu_origin.get('rpy')=='0 0 0'
        ET.SubElement(base,'site',name='imu',pos=imu_origin.attrib['xyz'],size='.001')
        sensors = ET.SubElement(tree.getroot(),'sensor')
        for tag in ['accelerometer','gyro']:
            ET.SubElement(sensors,tag,site='imu')
        self.m = mj.MjModel.from_xml_string(ET.tostring(tree.getroot(),encoding='unicode'))
        self.m.opt.ls_iterations=max(100,self.m.opt.ls_iterations)
        self.d = mj.MjData(self.m)
        self.base = self.m.body('base').id
        self.payload=self.m.body("payload").id
        self.payload_ipos=self.m.body_ipos[self.payload].copy()
        self.payload_inertia=self.m.body_inertia[self.payload].copy()
        self.mass0 = self.m.body_mass.copy()
        self.ipos0 = self.m.body_ipos[self.base].copy()
        self.inertia0 = self.m.body_inertia[self.base].copy()
        self.floor = self.m.geom('floor').id
        self.feet = np.array([self.m.geom(l+'_sole').id for l in ['FL','FR','RL','RR']])
        self.m.dof_solref[6:]=[.004,1.]
        self.m.dof_solimp[6:,:2]=[.998,.9995]
        self.m.dof_frictionloss[6:]=.2
    def reset(self,q,quat,mass=16.2,com=.0075,floor=.8,head_kg=0.):
        m,d=self.m,self.d
        m.body_mass[:] = self.mass0
        m.body_mass[self.base] += mass-self.mass0.sum()
        assert m.body_mass[self.base]>0 and abs(m.body_mass.sum()-mass)<1e-6
        m.body_inertia[self.base] = self.inertia0*m.body_mass[self.base]/self.mass0[self.base]


        m.body_mass[self.base]-=head_kg
        m.body_mass[self.payload]+=head_kg
        m.body_inertia[self.base]=self.inertia0*m.body_mass[self.base]/self.mass0[self.base]
        fraction=head_kg/m.body_mass[self.payload]
        m.body_ipos[self.payload]=self.payload_ipos+[.29*fraction,0,0]
        m.body_inertia[self.payload]=self.payload_inertia+[0,head_kg*(1-fraction)*.29**2,head_kg*(1-fraction)*.29**2]
        m.body_ipos[self.base]=self.ipos0
        mj.mj_setConst(m,d)

        mj.mj_resetData(m,d)
        d.qpos[7:]=np.tile([0.,.78,-1.50],4)
        mj.mj_forward(m,d)
        whole_com_x=d.subtree_com[self.base,0]-d.xpos[self.base,0]
        m.body_ipos[self.base,0]+=(com-whole_com_x)*mass/m.body_mass[self.base]
        m.geom_friction[self.floor,0]=floor
        mj.mj_setConst(m,d)
        mj.mj_resetData(m,d)
        d.qpos[3:7]=quat
        d.qpos[7:]=q
        mj.mj_forward(m,d)
        d.qpos[2] += .022-d.geom_xpos[self.feet,2].min()
        mj.mj_forward(m,d)
