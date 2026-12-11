import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from check_s9_wrist_features import TrainingWristFeatureCheck


class TestTrainingWristFeatureCheck(unittest.TestCase):
    def test_full_batch_and_independent_missed_capture(self):
        for live_ok, miss_ok, enabled in [(True, True, True), (False, True, False), (True, False, False)]:
            with self.subTest(live_ok=live_ok, miss_ok=miss_ok), tempfile.TemporaryDirectory() as tmp:
                policy = SimpleNamespace(delay=1, _target_image_shape=torch.eye(24)[:3],
                                         optics=SimpleNamespace(reuse_wrist_features=False))
                verifier = TrainingWristFeatureCheck(tmp, 7)
                image = torch.ones(3,4,96,128)
                joints, goal = torch.zeros(3,420), torch.ones(3,4)
                def compare(ctrl, frames, bases, goals):
                    self.assertEqual(len(frames), 4)
                    if goals.shape[0] == 3:
                        self.assertTrue(torch.equal(ctrl._target_image_shape,policy._target_image_shape))
                        self.assertTrue((frames == 1.).all())
                        return dict(passed=live_ok, valid=12, missed_per_tick=[0,0,0,0])
                    self.assertEqual(ctrl._target_image_shape.shape, (1,24))
                    self.assertTrue((frames[1,0,:3] == 0).all())
                    self.assertTrue((frames[1,0,3] == 1).all())
                    return dict(passed=miss_ok, missed_per_tick=[0,1,0,0])
                with patch('check_s9_wrist_features.check_wrist_features', side_effect=compare) as probe:
                    for _ in range(6):
                        verifier.capture(policy, image, joints, goal)
                self.assertEqual(probe.call_count, 2)
                self.assertTrue(verifier.finished)
                self.assertEqual(len(verifier.samples), 0)
                self.assertEqual(policy.optics.reuse_wrist_features, enabled)
                self.assertTrue((image == 1.).all())
                record = json.loads((Path(tmp)/'wrist_feature_reuse.json').read_text())
                self.assertEqual((record['update'],record['enabled']), (7,enabled))

    def test_short_first_episode_keeps_legacy_optics(self):
        with tempfile.TemporaryDirectory() as tmp:
            verifier = TrainingWristFeatureCheck(tmp,9)
            verifier.close_episode()
            record = json.loads((Path(tmp)/'wrist_feature_reuse_00009.json').read_text())
            self.assertEqual(record['collected_ticks'], 0)
            self.assertFalse(record['enabled'])


if __name__ == '__main__':
    unittest.main()
