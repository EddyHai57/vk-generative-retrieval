import json
import os
import pickle
import subprocess
import sys

import numpy as np
import pytest
import torch

from lsvd.generator_data import (GeneratorData, ItemVectors, SIDBundle,
                                 export_item_vectors, prepare_sid_bundle)
from lsvd.generator_decode import DecodeConfig
from lsvd.generator_training import config_from_plan, fit_generator
from lsvd.pre_rental_deploy import sha256_file, verify_results
from test_generator_data import inputs


@pytest.fixture
def generator_inputs(inputs, tmp_path):
    _, tensors, source, checkpoint, _, _, _ = inputs
    sid_path, vector_path = tmp_path / 'sid', tmp_path / 'vectors'
    prepare_sid_bundle(source, tensors, sid_path)
    export_item_vectors(tensors, checkpoint, vector_path, batch_size=128)
    sid, vectors = SIDBundle(sid_path), ItemVectors(vector_path)
    dataset = GeneratorData(tensors, sid, vectors)
    settings = dict(k=10, beam_widths=[10, 10, 10], ranking_workers=1)
    run = dict(id='event-fixture', kind='generator', seed=42, epochs=2, patience=3,
               precision='fp32', history_mode='event', shared_head=True, batch_size=256,
               sid_bundle=str(sid_path), sid_sha256=sid.sha256, item_vectors=str(vector_path),
               item_vectors_sha256=vectors.sha256, decode=settings)
    plan = tmp_path / 'plan.json'
    plan.write_text(json.dumps({'runs': [run]}))
    identity = dict(data_sha256=sha256_file(tensors / 'manifest.json'), sid_sha256=sid.sha256,
                    item_vectors_sha256=vectors.sha256, plan_sha256=sha256_file(plan),
                    external_checkpoint_sha256=None)
    return tensors, plan, run, dataset, config_from_plan(run, sid, vectors), identity


def test_resume_after_epoch_through_final_evaluation(generator_inputs, tmp_path):
    _, _, run, dataset, config, identity = generator_inputs
    torch.set_num_threads(1)
    options = dict(identity=identity, positions=dataset.main_positions[:8],
                   decode=DecodeConfig(**run['decode']), replicates=2)
    first = tmp_path / 'first'
    paused = fit_generator(dataset, config, 'cpu', first, **options, control=lambda session, phase:
                           phase == 'training' and len(session.progress['epochs']) == 1)
    checkpoint = first / 'checkpoints' / paused['checkpoint']
    resumed = fit_generator(dataset, config, 'cpu', tmp_path / 'resumed', **options,
                            resume=checkpoint)
    assert resumed['status'] == 'complete' and resumed['steps'] == 2
    assert len(resumed['epochs']) == 2
    assert (tmp_path / 'resumed/evaluation/full_sid/all/metrics.csv').is_file()
    saved = torch.load(checkpoint, weights_only=True)
    supply = saved['training_state']['progress']['epochs'][0]['supply']['full_sid'][200]
    assert all(type(supply[name]) is float for name in ('p10', 'p50', 'p90'))
    assert all(type(supply[name]) is int for name in ('short_users', 'users'))


def test_generator_loader_scopes_legacy_numpy_types(tmp_path):
    from lsvd.two_tower_checkpoint import load_generator_checkpoint

    legacy = tmp_path / 'legacy.pt'
    torch.save({'supply': {'p50': np.float64(42.5)}}, legacy)
    with pytest.raises(pickle.UnpicklingError, match='scalar'):
        torch.load(legacy, weights_only=True)
    state = load_generator_checkpoint(legacy)
    assert state['supply']['p50'] == 42.5
    with pytest.raises(pickle.UnpicklingError, match='scalar'):
        torch.load(legacy, weights_only=True)


def test_final_eval_cli_rejects_incomplete_and_preserves_finished_step(generator_inputs, tmp_path):
    from lsvd.generator_training import model_tensor_sha256
    from lsvd.two_tower_checkpoint import CheckpointManager

    tensors, plan, run, dataset, config, identity = generator_inputs
    torch.set_num_threads(1)
    original = tmp_path / 'original'
    original_run = original / 'runs' / run['id']
    (original / 'queue-plan.json').parent.mkdir()
    (original / 'queue-plan.json').write_text(json.dumps(dict(
        git_commit='a6eb72717c428b027889b8f4582f34eb0bd0efe0',
        plan_sha256=identity['plan_sha256'], data_sha256=identity['data_sha256'])))
    options = dict(identity=identity, decode=DecodeConfig(**run['decode']), replicates=2)
    first = original_run / 'attempt-000001'
    incomplete = fit_generator(dataset, config, 'cpu', first, **options, control=lambda session, phase:
                               phase == 'training' and len(session.progress['epochs']) == 1)
    incomplete_path = first / 'checkpoints' / incomplete['checkpoint']
    finished = original_run / 'attempt-000002'
    trained = fit_generator(dataset, config, 'cpu', finished, **options, resume=incomplete_path)
    manager = CheckpointManager(finished / 'checkpoints', create=False)
    hashes = {p: sha256_file(p) for p in original.rglob('*') if p.is_file()}

    def cli(checkpoint, queue, *extra):
        return subprocess.run(
            [sys.executable, '-m', 'lsvd.pre_rental_queue', 'eval-final', '--plan', str(plan),
             '--run-id', run['id'], '--checkpoint', str(checkpoint), '--dataset', str(tensors),
             '--queue', str(queue), '--device', 'cpu', '--threads', '1', *extra],
            capture_output=True, text=True, env=dict(os.environ, OMP_NUM_THREADS='1'))

    rejected = cli(incomplete_path, tmp_path / 'rejected')
    assert rejected.returncode != 0 and 'training has not ended' in rejected.stderr
    queue = tmp_path / 'evaluation-only'
    preview = cli(manager.latest, queue, '--dry-run')
    assert preview.returncode == 0, preview.stderr
    assert json.loads(preview.stdout)['step'] == trained['steps']
    assert not queue.exists()
    done = cli(manager.latest, queue)
    assert done.returncode == 0, done.stderr
    status = json.loads((queue / 'status.json').read_text())
    results = queue / 'runs' / run['id'] / 'results'
    summary = json.loads((results / 'run_summary.json').read_text())
    assert status['status'] == 'complete' and status['step'] == summary['steps'] == trained['steps']
    assert summary['new_training_steps'] == 0
    assert summary['plan_sha256'] == identity['plan_sha256']
    assert summary['recovery_checkpoint_sha256'] == hashes[manager.latest]
    assert sha256_file(results / 'best.pt') == hashes[manager.best]
    assert summary['evaluated_model_sha256'] == model_tensor_sha256(
        torch.load(manager.best, weights_only=True)['model'])
    assert verify_results(results, formal=True, generator=True)['status'] == 'verified'
    assert not list(queue.glob('runs/*/attempt-*/epoch-*-order.npy'))
    assert {p: sha256_file(p) for p in original.rglob('*') if p.is_file()} == hashes
