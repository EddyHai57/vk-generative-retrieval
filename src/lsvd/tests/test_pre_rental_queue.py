import json
from pathlib import Path
import sys
import tempfile
import unittest
import subprocess

import pytest


def test_generator_plan_rejects_invalid_scaling(tmp_path):
    from lsvd.pre_rental_queue import load_plan

    run = dict(id='generator', kind='generator', seed=42, epochs=1, patience=3,
               precision='fp32', history_mode='event', shared_head=True,
               sid_bundle='sid', sid_sha256='a'*64, item_vectors='vectors',
               item_vectors_sha256='b'*64)
    plan = tmp_path / 'plan.json'
    for field, overrides in (
        ('d_model', dict(d_model=0)),
        ('heads', dict(heads=True)),
        ('head_dim', dict(head_dim=64.0)),
        ('encoder_layers', dict(encoder_layers=0)),
        ('encoder_layers', dict(architecture='lazy_decoder', encoder_layers=2)),
        ('decoder_layers', dict(decoder_layers=0)),
        ('ff', dict(ff=-1)),
        ('learning_rate', dict(learning_rate=-1)),
        ('learning_rate', dict(learning_rate=float('inf'))),
        ('learning_rate', dict(learning_rate=float('nan'))),
        ('learning_rate', dict(learning_rate=True)),
    ):
        plan.write_text(json.dumps({'runs': [dict(run, **overrides)]}))
        with pytest.raises(ValueError, match=field):
            load_plan(plan, 'cpu')


class QueueTests(unittest.TestCase):
    def test_resume_keeps_budget_unless_explicitly_increased(self):
        from lsvd.pre_rental_queue import Progress

        with tempfile.TemporaryDirectory() as folder:
            queue = Path(folder)
            (queue / 'status.json').write_text(json.dumps(
                dict(elapsed_seconds=3600, gpu_hours_limit=1)))
            self.assertEqual(Progress(queue, 'cuda', None).stop_reason(), 'gpu_hours')
            self.assertIsNone(Progress(queue, 'cuda', 2).stop_reason())

    def test_latest_checkpoint_follows_registry_across_attempts(self):
        from lsvd.pre_rental_queue import latest_checkpoint

        with tempfile.TemporaryDirectory() as folder:
            run = Path(folder)
            older = run / 'attempt-000001/checkpoints'
            older.mkdir(parents=True)
            (older / 'best.pt').touch()
            (older / 'latest.pt').touch()
            (older / 'checkpoints.json').write_text(json.dumps(
                dict(latest=['latest.pt'], best='best.pt', counter=2)))
            (run / 'attempt-000002/checkpoints').mkdir(parents=True)
            self.assertEqual(latest_checkpoint(run), older / 'latest.pt')

    def test_status_cli_does_not_report_killed_driver_as_running(self):
        with tempfile.TemporaryDirectory() as folder:
            queue = Path(folder)
            (queue / 'queue.lock').touch()
            status = dict(status='running', current_run='example-mean', epoch=1,
                          step=3, elapsed_seconds=5.0, remaining_training_seconds=2.0)
            (queue / 'status.json').write_text(json.dumps(status))
            result = subprocess.run([sys.executable, '-m', 'lsvd.pre_rental_queue',
                                     'status', '--queue', str(queue)],
                                    capture_output=True, text=True, check=True)
            recovered = json.loads(result.stdout)
            self.assertEqual(recovered['status'], 'interrupted')
            self.assertEqual(recovered['step'], 3)
