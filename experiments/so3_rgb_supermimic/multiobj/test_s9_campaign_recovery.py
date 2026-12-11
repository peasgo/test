import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock


CAMPAIGN = Path(__file__).resolve().parents[1]/'runs/fixed24_policy90'
with mock.patch.object(sys, 'path', [str(CAMPAIGN), *sys.path]):
    import continue_training as driver
    from reset_calibrated_imagination import run as paired_imagination
    import train_campaign as scheduler


FAKE_CHILD = """
import json
import os
from pathlib import Path
import signal
import sys

root = Path(__file__).resolve().parent
name = sys.argv[sys.argv.index('--run-name') + 1] if '--run-name' in sys.argv else 'shape_ppo'
with (root/'attempts').open('a') as f:
    f.write(name + '\\n')
mode = json.loads((root/'modes').read_text())[name]
if mode == 'oom':
    print('CUDA out of memory', file=sys.stderr)
    sys.exit(75)
if mode == 'killed':
    os.kill(os.getpid(), signal.SIGKILL)
if mode == 'fail_once' and (root/'attempts').read_text().count(name) == 1:
    sys.exit(1)
path = root/f'{name}_eval'/'status.json'
path.parent.mkdir(exist_ok=True)
status = json.loads(path.read_text()) if path.exists() else {'rounds': []}
status['rounds'].append(dict(update=(len(status['rounds'])+1)*8, actor='fake.pt',
    dev=dict(hits=48, trials=48, cube_fell=0, mean_progress_deg=50)))
status['accepted'] = True
path.write_text(json.dumps(status))
if mode == 'commit_then_interrupt':
    sys.exit(1)
"""


class TestCampaignRetries(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(contextlib.ExitStack())
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        stack.enter_context(mock.patch.object(scheduler, 'RUN', self.root))
        stack.enter_context(mock.patch.object(scheduler.time, 'sleep'))
        stack.enter_context(contextlib.redirect_stderr(io.StringIO()))
        (self.root/'continue_training.py').write_text(FAKE_CHILD)
        (self.root/'dev').mkdir()
        self.score = dict(hits=11, trials=48, cube_fell=2, mean_progress_deg=17)
        (self.root/'dev/baseline.json').write_text(json.dumps({'raw_summary': {'correct': self.score}}))

    def setup_candidates(self, modes):
        recipes = {name: dict(initial_checks=1, worlds=96 if name == 'shape_ppo' else 384, arguments=[])
                   for name in modes}
        (self.root/'recipes.json').write_text(json.dumps(recipes))
        (self.root/'modes').write_text(json.dumps(modes))
        if len(modes) > 1:
            (self.root/'shape_ppo_eval').mkdir()
            (self.root/'shape_ppo_eval/status.json').write_text(json.dumps(
                {'rounds': [dict(update=8, dev=self.score, actor='existing.pt')]}))

    def test_large_oom_keeps_history_and_selects_small_candidate(self):
        self.setup_candidates({'shape_ppo': 'success', 'large': 'oom'})
        scheduler.run()
        state = json.loads((self.root/'campaign.json').read_text())
        self.assertEqual(state['accepted_run'], 'shape_ppo')
        self.assertEqual(state['suspended_candidates']['large']['exit_code'], driver.TRAIN_CUDA_OOM_EXIT)
        self.assertEqual(len(state['failure_history']), 3)
        self.assertEqual(state['evaluated_rounds'], {'large': 0, 'shape_ppo': 2})
        scheduler.run()
        self.assertEqual((self.root/'attempts').read_text().splitlines(), ['large']*3 + ['shape_ppo'])

    def test_unclassified_host_failure_stops_and_retains_all_candidates(self):
        self.setup_candidates({'shape_ppo': 'success', 'large': 'killed'})
        with self.assertRaisesRegex(RuntimeError, 'Campaign stopped'):
            scheduler.run()
        state = json.loads((self.root/'campaign.json').read_text())
        self.assertEqual(state['failure_history'][-1]['exit_code'], -9)
        self.assertEqual(state['failure_history'][-1]['outcome'], 'stopped')
        self.assertFalse(state.get('suspended_candidates'))
        self.assertEqual((self.root/'attempts').read_text().splitlines(), ['large']*3)

    def test_transient_failure_resumes_same_round(self):
        self.setup_candidates({'shape_ppo': 'fail_once'})
        scheduler.run()
        state = json.loads((self.root/'campaign.json').read_text())
        self.assertIn('recovered_utc', state['failure_history'][0])
        self.assertEqual(state['evaluated_rounds']['shape_ppo'], 1)
        self.assertEqual((self.root/'attempts').read_text().splitlines(), ['shape_ppo']*2)

    def test_child_which_committed_before_exit_is_not_run_again(self):
        self.setup_candidates({'shape_ppo': 'commit_then_interrupt'})
        scheduler.run()
        self.assertEqual((self.root/'attempts').read_text().splitlines(), ['shape_ppo'])
        self.assertEqual(json.loads((self.root/'campaign.json').read_text())['evaluated_rounds']['shape_ppo'], 1)

    def test_only_fresh_training_cuda_error_is_classified(self):
        (self.root/'multiobj').mkdir()
        trainer = self.root/'multiobj/train_s9_rgbd_ppo.py'
        loop = self.root/'multiobj/eval_s9_rgbd_actor.py'
        log = self.root/'previous.log'
        log.write_text('CUDA out of memory in an earlier attempt\n')
        failure = "raise RuntimeError('CUDA error 2: out of memory')"
        with mock.patch.object(driver, 'EXP', self.root), mock.patch.object(driver, 'REPO', self.root):
            trainer.write_text("raise RuntimeError('missing device')")
            with self.assertRaises(RuntimeError) as first:
                driver.execute(trainer.name, [], log)
            self.assertNotIsInstance(first.exception, driver.TrainingCudaOutOfMemory)
            trainer.write_text(failure)
            with self.assertRaises(driver.TrainingCudaOutOfMemory):
                driver.execute(trainer.name, [], log)
            loop.write_text(failure)
            with self.assertRaises(RuntimeError) as evaluation:
                driver.execute(loop.name, [], log)
            self.assertNotIsInstance(evaluation.exception, driver.TrainingCudaOutOfMemory)


class TestPairedImagination(unittest.TestCase):
    def test_model_option_and_checkpoint_are_passed_together(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            prior = root / 'prior.pt'
            candidate = root / 'refreshed.pt'
            actor = root / 'actor.pt'
            prior.write_bytes(b'prior')
            actor.write_bytes(b'actor')
            checkpoint_hash = lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
            bootstrap = root / 'bootstrap'
            comparison = root / 'comparison'
            bootstrap.mkdir()
            comparison.mkdir()
            (bootstrap/'protocol.json').write_text(json.dumps(
                dict(world_model=str(prior), world_model_sha256=checkpoint_hash(prior), reward_config='reward.json')))
            (comparison/'protocol.json').write_text(json.dumps(dict(fit_args=['--updates', '24'])))
            with (mock.patch.object(paired_imagination, 'BOOTSTRAP', bootstrap),
                  mock.patch.object(paired_imagination, 'execute', side_effect=RuntimeError('stop after dispatch')) as execute,
                  contextlib.redirect_stdout(io.StringIO())):
                with self.assertRaisesRegex(RuntimeError, 'stop after dispatch'):
                    paired_imagination.run_pair(comparison, actor, checkpoint_hash(actor), 'legacy',
                                                ['--compare-world-model', str(candidate)], {'refreshed': 'refreshed'})
            script, command, _ = execute.call_args.args
            self.assertEqual(script, 'train_s9_rgbd_actor.py')
            i = command.index('--compare-world-model')
            self.assertEqual(command[i + 1], str(candidate))

    def test_incomplete_actor_is_not_published_then_retry_uses_complete_artifacts(self):
        with tempfile.TemporaryDirectory() as directory, contextlib.redirect_stdout(io.StringIO()):
            root = Path(directory)
            model, source = root/'wm.pt', root/'actor.pt'
            model.write_bytes(b'world model')
            source.write_bytes(b'initial actor')
            bootstrap, comparison = root/'bootstrap', root/'comparison'
            bootstrap.mkdir()
            comparison.mkdir()
            (bootstrap/'protocol.json').write_text(json.dumps(dict(
                world_model=str(model), world_model_sha256=hashlib.sha256(model.read_bytes()).hexdigest(),
                reward_config='reward.json')))
            (comparison/'protocol.json').write_text(json.dumps(dict(fit_args=[], diagnostic_seeds=[123])))
            cases = {'candidate': 'candidate'}
            original = comparison/'training/candidate'
            original.mkdir(parents=True)
            (original/'actor.pt').write_bytes(b'partial earlier attempt')

            def fit(script, args, log, *, complete):
                staged = Path(args[args.index('--out') + 1])/'candidate'
                self.assertNotEqual(staged, original)
                staged.mkdir(parents=True)
                (staged/'actor.pt').write_bytes(b'new candidate')
                if complete:
                    (staged/'training.json').write_text('{}')

            evaluated = dict(raw_summary={'correct': {'hits': 0}})
            digest = hashlib.sha256(source.read_bytes()).hexdigest()
            with mock.patch.object(paired_imagination, 'BOOTSTRAP', bootstrap):
                with mock.patch.object(paired_imagination, 'execute', side_effect=lambda *a: fit(*a, complete=False)):
                    with self.assertRaisesRegex(RuntimeError, 'did not produce all Actor artifacts'):
                        paired_imagination.run_pair(comparison, source, digest, 'legacy', [], cases)
                self.assertEqual((original/'actor.pt').read_bytes(), b'partial earlier attempt')
                with (mock.patch.object(paired_imagination, 'execute', side_effect=lambda *a: fit(*a, complete=True)),
                      mock.patch.object(paired_imagination, 'evaluate', return_value=evaluated),
                      mock.patch.object(paired_imagination, 'compare', return_value={})):
                    paired_imagination.run_pair(comparison, source, digest, 'legacy', [], cases)
            self.assertEqual((original/'actor.pt').read_bytes(), b'new candidate')
            displaced, = comparison.glob('training-incomplete-*')
            self.assertEqual((displaced/'candidate/actor.pt').read_bytes(), b'partial earlier attempt')


if __name__ == '__main__':
    unittest.main()
