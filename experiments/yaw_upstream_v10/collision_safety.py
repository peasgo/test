"""Read-only historical v9 operating flags, never termination criteria. Normal hand--cube contact is allowed.

Thresholds are conservative experimental simulator budgets, not measured motor
or contact ratings. Parent/weld collision semantics and physical masks stay intact.
"""
from pathlib import Path
import hashlib
import numpy as np
import torch
import warp as wp
import mujoco

POLICY = dict(schema='all_joint_operating_safety_v1',
    unintended_penetration_tolerance_m=.0001,unintended_normal_force_detection_N=.05,
    grasp_impact_approach_speed_m_s=.05,grasp_impact_normal_force_N=.5,
    cube_penetration_limit_m=.002,actual_joint_speed_budget_rad_s=.6,
    actual_randomized_effort_fraction_budget=.60,
    scope='Experimental simulator operating budgets; not hardware ratings or measured-current limits.',
    normal_grasp_contact_allowed=True,abrupt_cube_velocity_kicks_enabled=False)
CATEGORIES=('hand_cube','nonadjacent_hand_hand','moving_hand_fixture','cube_fixture')
FLAG_NAMES={1:'nonadjacent_hand_contact',2:'moving_hand_fixture_contact',4:'cube_fixture_contact',
            8:'hard_hand_cube_impact',16:'cube_penetration',32:'actual_joint_speed_budget',64:'actual_joint_load_budget'}

def topology(model,binding):
    assert int(model.nexclude)==0,'Explicit body exclusions require safety-coverage review'
    assert not (int(model.opt.disableflags)&int(mujoco.mjtDisableBit.mjDSBL_CONTACT|mujoco.mjtDisableBit.mjDSBL_CONSTRAINT)),'Physical contacts/constraints disabled'
    hand=np.zeros(model.ngeom,dtype=bool)
    for name in binding['hand_geoms']:hand[model.geom('robot/'+name).id]=True
    cube=model.geom('cube/cube_geom').id
    category=np.zeros((model.ngeom,model.ngeom),dtype=np.int32)
    enabled=(model.geom_contype|model.geom_conaffinity)!=0
    counts=dict.fromkeys(CATEGORIES,0);masked=[]
    for i in range(model.ngeom):
        if not enabled[i]:continue
        for j in range(i+1,model.ngeom):
            if not enabled[j]:continue
            bi,bj=int(model.geom_bodyid[i]),int(model.geom_bodyid[j]);wi,wj=int(model.body_weldid[bi]),int(model.body_weldid[bj])
            if wi==wj:continue
            pi=int(model.body_weldid[model.body_parentid[wi]]);pj=int(model.body_weldid[model.body_parentid[wj]])
            # Only hand-link adjacency is mechanically permitted. World-fixed
            # palm/fixtures share weld0: applying this exception to every pair
            # would wrongly hide cube--palm, cube--table and proximal--fixture.
            if hand[i] and hand[j] and (wi==pj or wj==pi):continue
            c=0
            if i==cube or j==cube:c=1 if hand[j if i==cube else i] else 4
            elif hand[i] and hand[j]:c=2
            elif hand[i] or hand[j]:
                if int(model.body_weldid[bi if hand[i] else bj])!=0:c=3
            category[i,j]=category[j,i]=c
            if c:
                counts[CATEGORIES[c-1]]+=1
                if not ((model.geom_contype[i]&model.geom_conaffinity[j]) or (model.geom_contype[j]&model.geom_conaffinity[i])):masked.append([model.geom(i).name,model.geom(j).name])
    joints=[model.joint('robot/'+n).id for n in binding['action_joints']];acts=[]
    for j in joints:
        ids=np.flatnonzero(model.actuator_trnid[:,0]==j);assert len(ids)==1,(j,ids);acts.append(int(ids[0]))
    gear=np.asarray(model.actuator_gear[acts]);assert np.all(gear[:,0]==1) and np.all(gear[:,1:]==0),'Operating torque budget requires verified unit joint transmission'
    audit=dict(collision_masks_changed=False,parent_weld_filter_preserved=True,potential_nonadjacent_pairs=counts,
        masked_critical_pairs=masked,joint_names=binding['action_joints'],unit_joint_transmission_verified=True,
        explicit_body_exclusions=0,physical_contacts_and_constraints_enabled=True,
        source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),policy=POLICY)
    assert not masked,('Collision masks hide safety-relevant pairs',masked[:8])
    return category,np.asarray(model.jnt_dofadr[joints],dtype=np.int32),np.asarray(acts,dtype=np.int32),audit

def _flags(env):
    m=getattr(env,'_contact_monitor',None)
    return torch.zeros(env.num_envs,dtype=torch.int32,device=env.device) if m is None else wp.to_torch(m.step_safety_flags)
def unintended_contact(env):return (_flags(env)&31)!=0
def actual_joint_speed_budget(env):return (_flags(env)&32)!=0
def actual_joint_load_budget(env):return (_flags(env)&64)!=0
