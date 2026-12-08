import csv
import json
import math

import numpy as np
import pytest
import torch

from lsvd import generator_training as training
from lsvd.pre_rental_queue import load_plan, write_step_log
from lsvd.two_tower_tensors import PositiveIndex


RECIPE = dict(grad_clip_norm=1.0, warmup_steps=2000, schedule='cosine', min_lr_ratio=0.1)


@pytest.mark.parametrize('recipe', (None, RECIPE), ids=('no-recipe', 'recipe'))
def test_legacy_model_fingerprint(tmp_path, recipe):
    class Dataset:
        main_positions = np.arange(32)

        def training_batch(self, positions):
            count = len(positions)
            keys = torch.as_tensor(positions.copy())
            codes = torch.stack((keys % 4, (keys // 4) % 4, keys // 16), dim=1)
            vectors = keys[:, None].float() + torch.arange(1, 5).float()
            history = dict(codes=codes[:, None, :], valid=torch.ones(count, 1).bool(),
                           cold=vectors[:, None, :], feedback=torch.zeros(count, 1, 9),
                           ratio=torch.zeros(count, 1), place=torch.ones(count, 1).long(),
                           gap=torch.ones(count, 1).long(), position=torch.zeros(count, 1).long())
            positives = PositiveIndex.from_sets([set() for _ in range(count)]).batch(
                torch.arange(count))
            return history, codes, vectors, keys, positives, torch.full((count,), 1/32), torch.ones(count)

    torch.set_num_threads(1)
    small = training.GeneratorConfig(size=4, vector_dim=4, d_model=16, heads=2, head_dim=8,
                                     encoder_layers=1, decoder_layers=1, ff=32, batch_size=4)
    session = training.GeneratorSession(Dataset(), small, 'cpu', tmp_path / 'legacy',
                                        identity={}, recipe=recipe)
    for _ in range(5):
        session.step()
    digest = training.model_tensor_sha256(session.model.state_dict())
    print(('NO_RECIPE' if recipe is None else 'RECIPE') + '_MODEL_SHA256=' + digest)


def test_recipe_lr_formula():
    from lsvd.generator_training import recipe_lr_multiplier

    last = 690_776
    for step, expected in {0: 0., 1: 1/2000, 1000: .5, 2000: 1.,
                           (2000 + last) // 2: .55, last: .1}.items():
        assert recipe_lr_multiplier(step, last, RECIPE) == pytest.approx(expected, abs=1e-15)


@pytest.fixture
def sessions(monkeypatch, tmp_path):
    class Model(torch.nn.Module):
        def __init__(self, _config, *, input_norm=False):
            super().__init__()
            self.weights = torch.nn.Parameter(torch.tensor([1., 1.]))

        def loss(self, scale):
            sid = self.weights @ scale
            return sid, sid, sid * 0

    class Dataset:
        main_positions = np.arange(3200)

        def training_batch(self, _positions):
            return (torch.tensor([3., 4.]),)

    monkeypatch.setattr(training, 'GeneratorModel', Model)
    cfg = training.GeneratorConfig(batch_size=2, epochs=2)

    def session(name, recipe=RECIPE, **kwargs):
        return training.GeneratorSession(Dataset(), cfg, 'cpu', tmp_path / name,
                                         identity={'test': 1}, recipe=recipe, **kwargs)

    return session


def test_recipe_clips_and_replays_both_schedule_phases(sessions, monkeypatch):
    from lsvd.generator_training import recipe_lr_multiplier

    clip = torch.nn.utils.clip_grad_norm_
    measured = []

    def record_clip(parameters, max_norm, **kwargs):
        norm = clip(parameters, max_norm, **kwargs)
        measured.append(float(norm))
        return norm

    monkeypatch.setattr(torch.nn.utils, 'clip_grad_norm_', record_clip)
    complete = sessions('complete')
    first = complete.step()
    assert first['grad_norm'] == measured[0] == 5.
    assert torch.linalg.vector_norm(complete.model.weights.grad) <= 1.
    assert first['lr'] == complete.config.learning_rate * recipe_lr_multiplier(1, 3200, RECIPE)
    checkpoints = {}
    for step in range(2, 2401):
        complete.step()
        if step in (1000, 2200):
            checkpoints[step] = complete.save()
    for step, checkpoint in checkpoints.items():
        resumed = sessions(f'resume-{step}', resume=checkpoint)
        assert resumed.global_step == step
        for number in range(step + 1, 2401):
            actual = resumed.step()
            assert actual['lr'] == complete.records[number - 1]['lr']
        torch.testing.assert_close(resumed.model.weights, complete.model.weights, rtol=0, atol=0)
    with pytest.raises(ValueError, match='recipe'):
        sessions('missing-recipe', recipe=None, resume=checkpoints[2200])
    legacy = sessions('legacy', recipe=None)
    row = legacy.step()
    assert row['grad_norm'] == 5. and row['lr'] == legacy.config.learning_rate
    assert torch.linalg.vector_norm(legacy.model.weights.grad) == 5.
    with pytest.raises(ValueError, match='recipe'):
        sessions('extra-recipe', resume=legacy.save())


@pytest.mark.parametrize('value', (float('inf'), 1e20), ids=('nonfinite-element', 'finite-overflow'))
def test_recipe_rejects_nonfinite_norm_before_optimizer_step(sessions, value):
    from unittest.mock import patch

    session = sessions('overflow')
    session.model.weights.register_hook(lambda grad: torch.full_like(grad, value))
    with patch.object(session.optimizer, 'step', wraps=session.optimizer.step) as step:
        with pytest.raises(RuntimeError, match='non-finite'):
            session.step()
        step.assert_not_called()
    assert session.global_step == 0


def test_write_step_log_includes_new_fields_after_legacy_records(tmp_path):
    write_step_log(tmp_path, [dict(step=1, sid_loss=1.5),
                              dict(step=2, sid_loss=1.4, grad_norm=2.0, lr=0.0003)])
    with (tmp_path / 'training_steps.csv').open(newline='') as f:
        first, second = csv.DictReader(f)
    assert first == {'step': '1', 'sid_loss': '1.5', 'grad_norm': '', 'lr': ''}
    assert second == {'step': '2', 'sid_loss': '1.4', 'grad_norm': '2.0', 'lr': '0.0003'}


def test_recipe_plan_rejects_unknown_keys_wrong_types_or_values(tmp_path):
    run = dict(id='event', kind='generator', seed=42, epochs=4, patience=3,
               precision='fp32', history_mode='event', shared_head=True,
               sid_bundle='sid', sid_sha256='a'*64, item_vectors='vectors', item_vectors_sha256='b'*64)
    plan = tmp_path / 'plan.json'
    plan.write_text(json.dumps({'runs': [dict(run, recipe=RECIPE)]}))
    assert load_plan(plan, 'cpu')[0]['recipe'] == RECIPE
    for bad in (None, dict(RECIPE, unknown=1), dict(RECIPE, warmup_steps=2000.),
                dict(RECIPE, grad_clip_norm=True), dict(RECIPE, schedule='linear'),
                dict(RECIPE, min_lr_ratio=math.nan), {key: value for key, value in RECIPE.items()
                                                     if key != 'min_lr_ratio'}):
        plan.write_text(json.dumps({'runs': [dict(run, recipe=bad)]}))
        with pytest.raises(ValueError, match='recipe'):
            load_plan(plan, 'cpu')
