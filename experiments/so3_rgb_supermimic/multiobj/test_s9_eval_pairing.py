"""Regression for GPU replays with one changed start in an otherwise identical batch."""
import copy
import unittest

from eval_s9_rgbd_actor import strict_pairs


class TestWorldPairing(unittest.TestCase):
    def test_changed_initial_pixels_keep_both_raw_arms_and_exclude_only_their_world(self):
        original = {'per_world': [{'state': 's0', 'wrist': 'im0'}, {'state': 's1', 'wrist': 'im1'}]}
        other = copy.deepcopy(original)
        other['per_world'][1]['wrist'] = 'different_image'
        rows = [dict(seed=17, world=i+3, hit=bool(i), cube_fell=False, ended_early=False,
                     initial_deg=45., min_deg=10., final_deg=25.) for i in range(2)]
        result = dict(requested_modes=['correct', 'opposite'], world_ids={'17': [3, 4]},
                      arm_fingerprints={'17': {'correct': original, 'opposite': other}},
                      trials={'correct': rows, 'opposite': copy.deepcopy(rows)},
                      first_actions={'17': {'correct': [[.25], [.5]], 'opposite': [[0.], [0.]]}})
        strict_pairs(result)
        self.assertEqual(result['matching']['17']['matched_worlds'], [3])
        self.assertEqual(result['matching']['17']['excluded_worlds'], {'4': {'opposite': ['wrist']}})
        self.assertEqual(result['raw_summary']['correct']['hits'], 1)
        self.assertEqual(result['summary']['correct']['hits'], 0)
        self.assertEqual(result['first_action_mean_abs_correct_opposite'], .25)

        other['per_world'][0]['state'] = 'different_state'
        strict_pairs(result)
        self.assertEqual(result['matched_trial_starts'], 0)
        self.assertIsNone(result['summary']['correct']['mean_min_deg'])
        self.assertEqual(len(result['trials']['correct']), 2)


if __name__ == '__main__':
    unittest.main()
