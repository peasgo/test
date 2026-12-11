"""Read-only native-substep contact/speed/effort reductions with persistent evidence."""
import json
from pathlib import Path
import numpy as np
import torch
import warp as wp
from mujoco_warp._src.support import contact_force_fn
from mujoco_warp._src.types import vec5
from collision_safety import POLICY,CATEGORIES,FLAG_NAMES,topology

@wp.func
def point_velocity(cvel:wp.array2d(dtype=wp.spatial_vector),com:wp.array2d(dtype=wp.vec3),roots:wp.array(dtype=wp.int32),w:int,b:int,p:wp.vec3):
    v=cvel[w,b]
    return wp.spatial_bottom(v)-wp.cross(p-com[w,roots[b]],wp.spatial_top(v))

@wp.kernel
def clear_sums(sums:wp.array2d(dtype=wp.float32)):
    w,c=wp.tid();sums[w,c]=0.0

@wp.kernel
def contact_reduction(count:wp.array(dtype=wp.int32),pairs:wp.array(dtype=wp.vec2i),worlds:wp.array(dtype=wp.int32),
    dist:wp.array(dtype=wp.float32),position:wp.array(dtype=wp.vec3),frame:wp.array(dtype=wp.mat33),
    friction:wp.array(dtype=vec5),dimension:wp.array(dtype=wp.int32),address:wp.array2d(dtype=wp.int32),
    adhesion:wp.array(dtype=wp.float32),efc_force:wp.array2d(dtype=wp.float32),cone:int,njmax:int,
    category:wp.array2d(dtype=wp.int32),geom_body:wp.array(dtype=wp.int32),roots:wp.array(dtype=wp.int32),
    cvel:wp.array2d(dtype=wp.spatial_vector),com:wp.array2d(dtype=wp.vec3),cube:int,
    depths:wp.array2d(dtype=wp.float32),forces:wp.array2d(dtype=wp.float32),speeds:wp.array2d(dtype=wp.float32),
    powers:wp.array2d(dtype=wp.float32),impulses:wp.array2d(dtype=wp.float32),sums:wp.array2d(dtype=wp.float32),
    samples:wp.array2d(dtype=wp.int32),step_flags:wp.array(dtype=wp.int32),history_flags:wp.array(dtype=wp.int32),
    first_flag:wp.array(dtype=wp.int32),first_pair:wp.array2d(dtype=wp.int32),first_time:wp.array(dtype=wp.float32),time:wp.array(dtype=wp.float32),
    tolerance:float,detection_force:float,impact_speed:float,impact_force:float,cube_limit:float,dt:float):
    i=wp.tid()
    if i<count[0]:
        pair=pairs[i];w=worlds[i];c=category[pair[0],pair[1]]
        if c>0 and dist[i]<=0.0:
            depth=wp.max(0.0,-dist[i])
            f=contact_force_fn(cone,frame,friction,dimension,address,adhesion,efc_force,njmax,count,w,i,False)
            fn=wp.max(0.0,f[0]);p=position[i]
            relative=point_velocity(cvel,com,roots,w,geom_body[pair[1]],p)-point_velocity(cvel,com,roots,w,geom_body[pair[0]],p)
            normal=wp.vec3(frame[i][0,0],frame[i][0,1],frame[i][0,2])
            closing=wp.max(0.0,-wp.dot(relative,normal));j=c-1
            wp.atomic_max(depths,w,j,depth);wp.atomic_max(forces,w,j,fn)
            wp.atomic_max(speeds,w,j,closing);wp.atomic_max(powers,w,j,fn*closing)
            wp.atomic_add(impulses,w,j,fn*dt);wp.atomic_add(sums,w,j,fn);wp.atomic_add(samples,w,j,1)
            flag=int(0)
            if c==2 and (depth>tolerance or fn>detection_force):flag=1
            elif c==3 and (depth>tolerance or fn>detection_force):flag=2
            elif c==4 and (depth>tolerance or fn>detection_force):flag=4
            elif c==1 and closing>impact_speed and fn>impact_force:flag=8
            if (pair[0]==cube or pair[1]==cube) and depth>cube_limit:flag=flag|16
            if flag!=0:
                wp.atomic_or(step_flags,w,flag);wp.atomic_or(history_flags,w,flag)
                old=wp.atomic_cas(first_flag,w,0,flag)
                if old==0:
                    first_pair[w,0]=pair[0];first_pair[w,1]=pair[1];first_time[w]=time[w]

@wp.kernel
def total_reduction(sums:wp.array2d(dtype=wp.float32),peaks:wp.array2d(dtype=wp.float32),counts:wp.array(dtype=wp.int32)):
    w,c=wp.tid();wp.atomic_max(peaks,w,c,sums[w,c])
    if c==0:counts[w]+=1

@wp.kernel
def joint_reduction(qvel:wp.array2d(dtype=wp.float32),actuator_force:wp.array2d(dtype=wp.float32),
    forcerange:wp.array2d(dtype=wp.vec2),vadr:wp.array(dtype=wp.int32),actuator:wp.array(dtype=wp.int32),
    speeds:wp.array2d(dtype=wp.float32),torques:wp.array2d(dtype=wp.float32),squared:wp.array2d(dtype=wp.float32),
    utilization:wp.array2d(dtype=wp.float32),step_flags:wp.array(dtype=wp.int32),history_flags:wp.array(dtype=wp.int32),
    speed_budget:float,effort_fraction:float,dt:float):
    w,j=wp.tid();v=wp.abs(qvel[w,vadr[j]]);tau=wp.abs(actuator_force[w,actuator[j]])
    limits=forcerange[w%forcerange.shape[0],actuator[j]];limit=wp.max(wp.abs(limits[0]),wp.abs(limits[1]))
    ratio=tau/wp.max(limit,1.e-12)
    wp.atomic_max(speeds,w,j,v);wp.atomic_max(torques,w,j,tau);squared[w,j]+=tau*tau*dt
    wp.atomic_max(utilization,w,j,ratio)
    flag=int(0)
    if v>speed_budget:flag=flag|32
    if ratio>effort_fraction+1.e-6:flag=flag|64
    if flag!=0:
        wp.atomic_or(step_flags,w,flag);wp.atomic_or(history_flags,w,flag)

class OperatingSafetyMonitor:
    def __init__(self,env):
        self.env=env;sim=env.sim;native=sim.mj_model;device=sim.wp_device
        binding=json.loads((Path(__file__).resolve().parent/'bindings.json').read_text())
        categories,vadr,acts,self.topology_audit=topology(native,binding);self.joint_names=binding['action_joints']
        self.category=wp.array(categories,dtype=wp.int32,device=device)
        self.geom_body=wp.array(np.asarray(native.geom_bodyid,dtype=np.int32),dtype=wp.int32,device=device)
        self.roots=wp.array(np.asarray(native.body_rootid,dtype=np.int32),dtype=wp.int32,device=device)
        self.vadr=wp.array(vadr,dtype=wp.int32,device=device);self.actuator=wp.array(acts,dtype=wp.int32,device=device)
        for n in ('depths','forces','speeds','powers','impulses','sums','total_forces'):
            setattr(self,n,wp.zeros((env.num_envs,4),dtype=wp.float32,device=device))
        self.contact_samples=wp.zeros((env.num_envs,4),dtype=wp.int32,device=device)
        for n in ('physics_samples','step_flags','history_flags'):setattr(self,n,wp.zeros(env.num_envs,dtype=wp.int32,device=device))
        self.first_contact_flag=wp.zeros(env.num_envs,dtype=wp.int32,device=device)
        self.first_contact_pair=wp.zeros((env.num_envs,2),dtype=wp.int32,device=device)
        self.first_contact_time=wp.zeros(env.num_envs,dtype=wp.float32,device=device)
        for n in ('joint_speeds','joint_torques','joint_torque_squared','effort_utilization'):
            setattr(self,n,wp.zeros((env.num_envs,21),dtype=wp.float32,device=device))

    def launch(self):
        sim=self.env.sim;d=sim.wp_data;device=sim.wp_device;native=sim.mj_model
        wp.launch(clear_sums,dim=(self.env.num_envs,4),inputs=[self.sums],device=device)
        wp.launch(contact_reduction,dim=d.naconmax,inputs=[d.nacon,d.contact.geom,d.contact.worldid,d.contact.dist,
            d.contact.pos,d.contact.frame,d.contact.friction,d.contact.dim,d.contact.efc_address,d.contact.adhesion,
            d.efc.force,int(native.opt.cone),d.njmax,self.category,self.geom_body,self.roots,d.cvel,d.subtree_com,
            native.geom('cube/cube_geom').id,self.depths,self.forces,self.speeds,self.powers,self.impulses,self.sums,
            self.contact_samples,self.step_flags,self.history_flags,self.first_contact_flag,self.first_contact_pair,self.first_contact_time,d.time,
            POLICY['unintended_penetration_tolerance_m'],
            POLICY['unintended_normal_force_detection_N'],POLICY['grasp_impact_approach_speed_m_s'],
            POLICY['grasp_impact_normal_force_N'],POLICY['cube_penetration_limit_m'],float(native.opt.timestep)],device=device)
        wp.launch(total_reduction,dim=(self.env.num_envs,4),inputs=[self.sums,self.total_forces,self.physics_samples],device=device)
        wp.launch(joint_reduction,dim=(self.env.num_envs,21),inputs=[d.qvel,d.actuator_force,sim.wp_model.actuator_forcerange,
            self.vadr,self.actuator,self.joint_speeds,self.joint_torques,self.joint_torque_squared,self.effort_utilization,
            self.step_flags,self.history_flags,POLICY['actual_joint_speed_budget_rad_s'],POLICY['actual_randomized_effort_fraction_budget'],float(native.opt.timestep)],device=device)

    def reset_initial_history(self):
        # Constructor-only removal of compilation warmup reductions. Ordinary
        # clear(), depth scheduling and episode reset must never call this.
        for n in ('depths','forces','speeds','powers','impulses','sums','total_forces','contact_samples','physics_samples',
                  'step_flags','history_flags','joint_speeds','joint_torques','joint_torque_squared','effort_utilization',
                  'first_contact_flag','first_contact_pair','first_contact_time'):
            getattr(self,n).zero_()

    def result(self):
        def array(n):
            x=wp.to_torch(getattr(self,n));assert torch.isfinite(x).all(),n
            return x.detach().cpu().numpy().copy()
        flags=array('history_flags');counts=array('physics_samples');speed=array('joint_speeds');torque=array('joint_torques');util=array('effort_utilization')
        depth=array('depths');force=array('forces');closing=array('speeds');power=array('powers');total=array('total_forces');impulse=array('impulses');samples=array('contact_samples')
        first_flags=array('first_contact_flag');first_pairs=array('first_contact_pair');first_times=array('first_contact_time')
        rms=np.sqrt(array('joint_torque_squared')/np.maximum(counts[:,None]*float(self.env.sim.mj_model.opt.timestep),1.e-20))
        return dict(schema=POLICY['schema'],joint_names=self.joint_names,policy=POLICY,topology=self.topology_audit,all_physics_substeps=True,
            actual_randomized_effort_limits_used=True,effort_fraction_numeric_tolerance=1.e-6,
            safety_cannot_be_disabled_by_depth_schedule=True,history_preserved_by_clear_and_partial_reset=True,
            physics_substeps_per_world=counts.tolist(),history_flags=flags.tolist(),
            decoded_flags={str(i):[n for bit,n in FLAG_NAMES.items() if int(v)&bit] for i,v in enumerate(flags) if v},
            first_unsafe_contact_per_world={str(i):dict(flags=int(v),native_simulation_time_s=float(first_times[i]),
                geom_ids=first_pairs[i].tolist(),geom_names=[self.env.sim.mj_model.geom(int(g)).name for g in first_pairs[i]]) for i,v in enumerate(first_flags) if v},
            categories={n:dict(maximum_penetration_m=float(depth[:,i].max()),maximum_normal_force_N=float(force[:,i].max()),
                maximum_normal_approach_speed_m_s=float(closing[:,i].max()),maximum_normal_power_W=float(power[:,i].max()),
                maximum_total_normal_force_N=float(total[:,i].max()),cumulative_normal_impulse_Ns_per_world=impulse[:,i].tolist(),
                contact_substep_samples_per_world=samples[:,i].tolist()) for i,n in enumerate(CATEGORIES)},
            joint_speed_peak_rad_s_by_joint={n:float(speed[:,j].max()) for j,n in enumerate(self.joint_names)},
            joint_speed_peak_rad_s_per_world=speed.tolist(),
            joint_torque_peak_Nm_by_joint={n:float(torque[:,j].max()) for j,n in enumerate(self.joint_names)},
            joint_effort_fraction_peak_by_joint={n:float(util[:,j].max()) for j,n in enumerate(self.joint_names)},
            joint_effort_fraction_peak_per_world=util.tolist(),
            joint_torque_RMS_Nm_per_world=rms.tolist(),native_operating_safety_passed=not bool(flags.any()),
            scope='Read-only statistics, never reward or termination; native physics samples including any monitored reset physics. Joint torque uses verified unit transmission and actual randomized actuator force limits; no Kt/current conversion. Contact forces are native solved forces. FailureHead learns actual named termination labels; no analytic WM self/fixture contact-force prediction is claimed. Not hardware certification.')
