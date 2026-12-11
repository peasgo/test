"""Simulator contact labels used only to train the action-dependent latent transition."""
from contextlib import contextmanager

import mujoco
import torch


class HandContacts:
    def __init__(self, env, objects, names):
        from multiobj.eval_wm_action_pairs import contact_counts
        self.counts=contact_counts
        self.env,self.objects=env,objects
        fingers=("thumb","index","middle","ring","little")
        expected=[0]*5+[1]*4+[2]*4+[3]*4+[4]*4
        if [next((i for i,s in enumerate(fingers) if s in name.lower()),-1) for name in names]!=expected:
            raise ValueError(f"Unexpected finger order {names}")
        model=env.sim.mj_model
        groups=torch.zeros(model.ngeom,6)
        for gid in env.scene["robot"].indexing.geom_ids.tolist():
            body=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_BODY,int(model.geom_bodyid[gid])) or ""
            geom=mujoco.mj_id2name(model,mujoco.mjtObj.mjOBJ_GEOM,int(gid)) or ""
            name=(body+" "+geom).lower()
            group=next((i for i,s in enumerate(fingers) if s in name),5)
            groups[gid,group]=1.
        if (groups.sum(0)==0).any():
            raise ValueError("Missing finger or palm geometry")
        self.groups=groups.to(env.device)

    def read(self):
        return (self.counts(self.env,self.objects).float() @ self.groups)>0

    @torch.no_grad()
    def geometry(self, layout):
        """Group hand-object contact locations, normals and wrenches in the hand frame."""
        import mujoco_warp as mjwarp
        import warp as wp
        from mjlab.utils.lab_api.math import quat_apply_inverse

        sim = self.env.sim
        data = sim.data
        size = self.env.num_envs * self.groups.size(1)
        count = int(data.nacon[0].item())
        pairs = data.contact.geom[:count].long()
        first, second = pairs.T
        contact_object = self.objects.coll_gid
        object_first = first == contact_object
        other = torch.where(object_first, second, first)
        hand_geo = self.env.scene["robot"].indexing.geom_ids.long()
        matched = (object_first | (second == contact_object)) & torch.isin(other, hand_geo)
        matched &= data.contact.dist[:count] <= 1.e-4
        ids = matched.nonzero().flatten()
        result = self.groups.new_zeros(size, 16)
        if not len(ids):
            return result.view(self.env.num_envs, -1, 16)
        world = data.contact.worldid[:count][ids].long()
        hand_q = layout.base_q[world]
        group = self.groups[other[ids]].argmax(dim=-1)
        index = world * self.groups.size(1) + group
        com = self.env.scene["cube"].data.root_com_pos_w
        lever = quat_apply_inverse(hand_q, data.contact.pos[:count][ids] - com[world])
        sign = 1. - 2. * object_first[ids].float()
        normal = quat_apply_inverse(hand_q, data.contact.frame[:count][ids, 0] * sign[:, None])
        device = sim.wp_data.contact.pos.device
        with wp.ScopedDevice(device):
            ids_wp = wp.from_torch(ids.int(), dtype=wp.int32)
            wrench_wp = wp.empty(len(ids), dtype=wp.spatial_vector, device=device)
            mjwarp.contact_force(sim.wp_model, sim.wp_data, ids_wp, True, wrench_wp)
            world_wrench = wp.to_torch(wrench_wp) * sign[:, None]
        force = quat_apply_inverse(hand_q, world_wrench[:, :3])
        contact_torque = quat_apply_inverse(hand_q, world_wrench[:, 3:])
        moment = contact_torque + torch.linalg.cross(lever, force)
        geometry = torch.cat((torch.ones_like(sign[:, None]), lever, normal,
                              torch.linalg.cross(lever, normal), force, moment), dim=-1)
        result.index_add_(0, index, geometry)
        result[:, 1:10] /= result[:, :1].clamp_min(1.)
        return result.view(self.env.num_envs, -1, 16)

    @contextmanager
    def angular_impulse(self, layout):
        """Integrate the actual solved contact moments before observation forwarding."""
        manager = self.env.metrics_manager
        previous = manager.compute_substep
        existing = "compute_substep" in vars(manager)
        total = self.groups.new_zeros(self.env.num_envs, self.groups.size(1), 3)
        dt = self.env.physics_dt
        measured = 0

        def measure():
            nonlocal measured
            previous()
            total.add_(self.geometry(layout)[..., 13:16], alpha=dt)
            measured += 1

        manager.compute_substep = measure
        try:
            yield total
            if measured != self.env.cfg.decimation:
                raise ValueError("Contact impulse must cover every physics substep of the action")
        finally:
            if existing:
                manager.compute_substep = previous
            else:
                del manager.compute_substep
