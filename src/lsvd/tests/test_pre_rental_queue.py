import json
from pathlib import Path
import sys
import tempfile
import unittest
import subprocess

import pytest


def test_two_tower_plan_validates_diagnostics_and_feature_options(tmp_path):
    from lsvd.pre_rental_queue import load_plan

    run = dict(id='tower', structure='mlp_mean', seed=42, id_min_count=1,
               precision='fp32', epochs=1, patience=3, stats_presence_flag=True,
               weekly_stats_include_week0=False, history_platform_agent=True,
               eval_extra_diagnostics=True, stats_dropout=0.25, user_weight_alpha=2.0,
               ann_exact_users=0)
    plan = tmp_path / 'plan.json'
    plan.write_text(json.dumps({'runs': [run]}))
    assert load_plan(plan, 'cpu') == [run]
    for field, invalid in (
        ('stats_presence_flag', 1), ('weekly_stats_include_week0', 'false'),
        ('history_platform_agent', 0), ('eval_extra_diagnostics', None),
        ('stats_dropout', 1.0), ('stats_dropout', -0.1), ('stats_dropout', 0),
        ('user_weight_alpha', -0.1), ('user_weight_alpha', 2.1), ('user_weight_alpha', 1),
        ('ann_exact_users', -1), ('ann_exact_users', True), ('ann_exact_users', 1.0),
    ):
        plan.write_text(json.dumps({'runs': [dict(run, **{field: invalid})]}))
        with pytest.raises(ValueError, match=field):
            load_plan(plan, 'cpu')


def test_two_tower_plan_validates_item_combine_and_batch_size(tmp_path):
    from lsvd.pre_rental_queue import load_plan

    run = dict(id='tower', structure='dcn_causal', seed=42, id_min_count=1,
               precision='fp32', epochs=1, patience=3)
    plan = tmp_path / 'plan.json'
    for options in ({}, {'item_combine': 'sum', 'batch_size': 2},
                    {'item_combine': 'concat', 'batch_size': 2048}):
        entry = dict(run, **options)
        plan.write_text(json.dumps({'runs': [entry]}))
        assert load_plan(plan, 'cpu') == [entry]
    for field, invalid in (('item_combine', 'mean'), ('item_combine', None),
                           ('batch_size', 1), ('batch_size', 2.0), ('batch_size', True),
                           ('batch_size', '1024')):
        plan.write_text(json.dumps({'runs': [dict(run, **{field: invalid})]}))
        with pytest.raises(ValueError, match=field):
            load_plan(plan, 'cpu')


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
