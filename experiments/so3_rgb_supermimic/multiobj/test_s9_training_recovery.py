import copy
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import torch

from s9_training_state import check_initial_resume, legacy_publication, publish, save_atomic, write_configuration


def campaign_driver():
    path = Path(__file__).resolve().parents[1]/'runs/fixed24_policy90/continue_training.py'
    spec = importlib.util.spec_from_file_location('test_physical_campaign', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestPhysicalRecovery(unittest.TestCase):
    def test_correct_arm_survives_an_interrupted_or_nonmatching_control(self):
        driver = campaign_driver()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            package = root/'actor.pt'
            package.write_bytes(b'fixed actor')
            report = root/'acceptance.json'
            seeds, worlds = [41, 43], 96
            ids = list(range(worlds))
            rows = [dict(seed=s, world=w, object=w % 24, hit=w < 87) for s in seeds for w in ids]
            data = dict(complete=False, matched_trial_starts=0, actor_sha256=hashlib.sha256(package.read_bytes()).hexdigest(),
                        completed_arms={str(s): ['correct'] for s in seeds}, trials={'correct': rows},
                        world_ids={str(s): ids for s in seeds}, raw_summary={'correct': {'trials':192, 'hits':174}},
                        arm_fingerprints={str(s): {'correct': {'per_world': [{} for _ in ids]}} for s in seeds})
            report.write_text(json.dumps(data))
            with mock.patch.object(driver, 'execute'):
                self.assertEqual(driver.evaluate(package, report, worlds, seeds, ['correct'])['raw_summary']['correct']['hits'], 174)
                with self.assertRaises(ValueError):
                    driver.evaluate(package, report, worlds, seeds, ['correct', 'opposite'])
                data['complete'] = True
                for mode in ('opposite', 'zero'):
                    data['trials'][mode] = copy.deepcopy(rows)
                    data['raw_summary'][mode] = data['raw_summary']['correct'].copy()
                    for s in seeds:
                        data['completed_arms'][str(s)].append(mode)
                        data['arm_fingerprints'][str(s)][mode] = data['arm_fingerprints'][str(s)]['correct']
                report.write_text(json.dumps(data))
                driver.evaluate(package, report, worlds, seeds, ['correct', 'opposite', 'zero'])
                for k, v in [('seed', 43), ('object', 3), ('world', 1)]:
                    bad = copy.deepcopy(data)
                    bad['trials']['correct'][0][k] = v
                    self.assertFalse(driver.validate_requested_trials(bad, worlds, seeds, ['correct']))

    def test_initial_recovery_rejects_other_configs_and_missing_later_states(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder/'simulation').mkdir()
            check_initial_resume(folder, {'seed': 7})
            write_configuration(folder/'configuration.json', {'training': {'seed': 7}})
            check_initial_resume(folder, {'seed': 7})
            with self.assertRaises(ValueError):
                check_initial_resume(folder, {'seed': 8})
            (folder/'actor_00008.pt').touch()
            with self.assertRaises(ValueError):
                check_initial_resume(folder, {'seed': 7})

    def test_interrupted_commit_restores_alias_log_and_immutable_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            cfg = {'seed': 7}
            state = dict(update=8, actor={'bias': torch.tensor([.125])}, stats={'update':8,'hits':3},
                         export={'physical_ppo': dict(update=8, config=cfg)}, numbered=True)
            committed = folder/'training_state.pt'
            save_atomic(state, committed)
            (folder/'progress.jsonl').write_bytes(b'{"update":7}\n{"update":')
            publish(folder, torch.load(committed, weights_only=True), recovering=True)
            snap = folder/'actor_00008.pt'
            original = snap.read_bytes()
            pub = legacy_publication(folder, 8, cfg)
            self.assertTrue(torch.equal(pub['state_dict']['bias'], state['actor']['bias']))
            with self.assertRaises(ValueError):
                legacy_publication(folder, 8, {'seed': 8})
            publish(folder, state, recovering=True)
            self.assertEqual(snap.read_bytes(), original)
            snap.unlink()
            publish(folder, torch.load(committed, weights_only=True), recovering=True)
            self.assertEqual(snap.read_bytes(), original)
            self.assertEqual([json.loads(l)['update'] for l in (folder/'progress.jsonl').read_text().splitlines()], [7, 8])
            alias = torch.load(folder/'actor.pt', weights_only=True)
            self.assertTrue(torch.equal(alias['state_dict']['bias'], state['actor']['bias']))


if __name__ == '__main__':
    unittest.main()
