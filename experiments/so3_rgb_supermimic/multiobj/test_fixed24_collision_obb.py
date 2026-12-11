"""CPU regression for the optional fixed24 collision AABB mixture and partial resets."""
from contextlib import ExitStack
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
import warp as wp

from eval_s9_rgbd_actor import build_multiobj_rgb_env, eval_env_args, FIXED24_KIND


class Fixed24CollisionBounds(unittest.TestCase):
    @staticmethod
    def make_env(stack, count, mixed):
        wp.set_device("cpu")
        cfg = eval_env_args(dict(img_hw=(96, 128), vis_readout_kind=FIXED24_KIND), count, 8, 173901)
        if mixed:
            cfg.fixed24_mix_compiled_obb = True
        folder = Path(stack.enter_context(tempfile.TemporaryDirectory(prefix="revo3-obb-test-")))
        env, _, _, _, _, _, _, objects, _ = build_multiobj_rgb_env(
            cfg, folder, stack, device="cpu", enable_camera=False)
        return env, objects

    def test_only_collision_bounds_vary_and_replicas_stay_balanced(self):
        torch.set_num_threads(1)
        with ExitStack() as stack:
            env, obj = self.make_env(stack, 24, mixed=False)
            self.assertIsNone(obj.compiled_obb_active)
            torch.testing.assert_close(env.sim.model.geom_aabb[:, obj.coll_gid], obj.obj_aabb[obj.obj_idx],
                                       rtol=0, atol=0)
            torch.testing.assert_close(env.sim.model.geom_aabb[:, obj.vis_gid], obj.obj_aabb[obj.obj_idx],
                                       rtol=0, atol=0)

        with ExitStack() as stack:
            env, obj = self.make_env(stack, 72, mixed=True)
            m = env.sim.model
            active = obj.compiled_obb_active.clone()
            self.assertEqual(active.sum().item(), 36)
            self.assertTrue(torch.all(active[:24] != active[24:48]))
            self.assertEqual(active[48:].sum().item(), 12)
            self.assertTrue(torch.equal(obj.obj_idx, torch.arange(72) % 24))

            # Derive expected local boxes using the compiled collision mesh of each world.
            mesh_ids = m.geom_dataid[:, obj.coll_gid].clone()
            original_boxes = obj.obj_aabb[obj.obj_idx].clone()
            mj = env.sim.mj_model
            boxes = []
            for mid in mesh_ids.tolist():
                start = mj.mesh_vertadr[mid]
                vertices = mj.mesh_vert[start:start + mj.mesh_vertnum[mid]]
                vmin, vmax = vertices.min(axis=0), vertices.max(axis=0)
                boxes.append(np.stack(((vmin + vmax)/2, (vmax - vmin)/2)))
            compiled = torch.as_tensor(np.array(boxes))
            self.assertTrue(torch.any((compiled - original_boxes).abs() > .010))

            def check_current_boxes():
                torch.testing.assert_close(m.geom_aabb[:, obj.vis_gid], original_boxes, rtol=0, atol=0)
                torch.testing.assert_close(m.geom_dataid[:, obj.coll_gid], mesh_ids, rtol=0, atol=0)
                effective = torch.where(obj.compiled_obb_active[:, None, None], compiled, original_boxes)
                torch.testing.assert_close(m.geom_aabb[:, obj.coll_gid], effective, rtol=0, atol=0)

            check_current_boxes()
            partial = torch.tensor([4, 28, 30, 54, 61])
            obj.randomize_event(env, partial)
            expected = active.clone()
            expected[[54, 61]] = ~expected[[54, 61]]
            torch.testing.assert_close(obj.compiled_obb_active, expected, rtol=0, atol=0)
            check_current_boxes()
            obj.randomize_event(env, partial)
            torch.testing.assert_close(obj.compiled_obb_active, active, rtol=0, atol=0)
            check_current_boxes()


if __name__ == "__main__":
    unittest.main()
