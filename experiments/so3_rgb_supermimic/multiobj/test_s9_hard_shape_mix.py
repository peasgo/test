"""Physical reset and allocation regressions for the optional weighted fixed24 training batch."""
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import torch
import warp as wp
from eval_s9_rgbd_actor import build_multiobj_rgb_env, eval_env_args, FIXED24_KIND
from s9_goal_curriculum import HARD_SHAPE_IDS, ShapeGoalCurriculum, hard_shape_mix


class HardShapeMix(unittest.TestCase):
    def test_exact_balanced_1536_and_staggered_extra_slots(self):
        curriculum = ShapeGoalCurriculum(180., allow_nearer=True)
        totals = torch.zeros(5, dtype=torch.long)
        for update in range(241, 251):
            before = torch.get_rng_state()
            shapes, selected = hard_shape_mix(1536, update, 'cpu')
            self.assertTrue(torch.equal(torch.get_rng_state(), before))
            high, use = curriculum.sample_ceiling(shapes, update, selected=selected)
            self.assertEqual(use.sum().item(), 768)
            uniform = torch.arange(768) % 24
            self.assertTrue(torch.equal(uniform, shapes[:768]))
            self.assertTrue(torch.equal(use[:768], (torch.arange(768)//24 + uniform + update) % 2 == 0))
            self.assertTrue((high[use] == 45.).all() and (high[~use] == 180.).all())
            extra = torch.bincount(shapes[768:], minlength=24)
            self.assertEqual(extra.nonzero().flatten().tolist(), list(HARD_SHAPE_IDS))
            self.assertEqual(sorted(extra[list(HARD_SHAPE_IDS)].tolist()), [153, 153, 154, 154, 154])
            totals += extra[list(HARD_SHAPE_IDS)]
            for mask in (use, ~use):
                for interval in (slice(0, 768), slice(768, None)):
                    self.assertEqual(mask[interval].sum().item(), 384)
                self.assertEqual(torch.bincount(shapes[:768][mask[:768]]).tolist(), [16]*24)
                hard = torch.bincount(shapes[768:][mask[768:]], minlength=24)
                self.assertEqual(sorted(hard[list(HARD_SHAPE_IDS)].tolist()), [76, 77, 77, 77, 77])
        self.assertEqual(totals.tolist(), [1536]*5)

    def test_partial_batches_and_ordinary_curriculum_regression(self):
        for updates in (range(1, 21, 2), range(2, 21, 2)):
            self.assertEqual(sum(int(hard_shape_mix(1,u,'cpu')[1][0]) for u in updates), 5)
        for n in (1, 7, 32, 48, 95, 96, 1535, 1537):
            for u in (1, 2, 7, 20):
                ids, mask = hard_shape_mix(n, u, 'cpu')
                self.assertEqual(len(ids), n)
                self.assertLessEqual(abs(int(mask.sum())*2 - n), 1)
                cut = (n + (u-1) % 2) // 2
                for portion, pool in ((slice(None, cut), list(range(24))), (slice(cut, None), list(HARD_SHAPE_IDS))):
                    for select in (mask[portion], ~mask[portion], torch.ones_like(mask[portion])):
                        counts = torch.bincount(ids[portion][select], minlength=24)[pool]
                        self.assertLessEqual(int(counts.max()-counts.min()), 1)
        ordinary = torch.arange(1536) % 24
        curriculum = ShapeGoalCurriculum(180.)
        for u in (1, 2, 193):
            upper, selected = curriculum.sample_ceiling(ordinary, u)
            expected = (torch.arange(1536)//24 + ordinary + u) % 2 == 0
            self.assertTrue(torch.equal(selected, expected))
            self.assertEqual(torch.bincount(ordinary[selected]).tolist(), [32]*24)
            self.assertTrue((upper[~selected] == 180.).all())

    def test_real_fixed_mesh_material_bounds_and_partial_resets(self):
        wp.set_device('cpu')
        torch.set_num_threads(1)
        with ExitStack() as stack:
            folder = Path(stack.enter_context(TemporaryDirectory(prefix='s9-hard-shapes-')))
            cfg = eval_env_args(dict(img_hw=(96,128),vis_readout_kind=FIXED24_KIND), 48, 1., 715069)
            cfg.fixed24_mix_compiled_obb = True
            env, vec, _, _, _, _, _, obj, _ = build_multiobj_rgb_env(cfg,folder,stack,device='cpu',enable_camera=False)
            self.assertTrue(torch.equal(obj.obj_idx, torch.arange(48) % 24))
            for u in (1, 2, 3):
                ids, _ = hard_shape_mix(48,u,'cpu')
                obj.assign_fixed24_slots(ids, u)
                vec.reset()
                self.assertTrue(torch.equal(obj.obj_idx, ids))
                self.assertTrue(torch.equal(obj.mat_idx, (ids % 8).int()))
                for gid in (obj.coll_gid, obj.vis_gid):
                    self.assertTrue(torch.equal(env.sim.model.geom_dataid[:,gid], obj.mesh_ids_t[ids]))
                for h in ids.unique():
                    z = obj.compiled_obb_active[ids==h]
                    self.assertLessEqual(abs(int(z.sum())*2-len(z)),1)
                before = obj.compiled_obb_active.clone()
                subset = torch.tensor([1, 2, 17, 26, 38])
                obj.randomize_event(env, subset)
                torch.testing.assert_close(obj.obj_idx, ids, atol=0, rtol=0)
                changed = before.clone()
                changed[subset] ^= obj._unpaired_obb[subset]
                self.assertTrue(torch.equal(changed, obj.compiled_obb_active))


if __name__ == '__main__':
    unittest.main()
