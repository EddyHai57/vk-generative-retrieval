from dataclasses import replace
import json
from unittest.mock import patch

import pytest
import torch

from lsvd.pre_rental_queue import load_plan
from lsvd.two_tower import TowerConfig, corrected_loss
from lsvd.two_tower_data import encode_batch, synthetic
from lsvd.two_tower_run import training_step as warm_training_step
from lsvd.two_tower_tensors import TensorCatalog, TensorEventStore
from lsvd.two_tower_training import TensorTrainingSession


@pytest.fixture
def tensor_data():
    config = TowerConfig(dim=16, max_history=16, batch_size=16)
    catalog, store, _, _ = synthetic(config, user_count=4, item_count=900)
    catalog = TensorCatalog.from_catalog(catalog)
    return config, catalog, TensorEventStore.from_store(store, catalog)


def test_zero_weight_matches_warm_step_from_legacy_checkpoint(tmp_path, tensor_data):
    config, catalog, store = tensor_data
    original = TensorTrainingSession(catalog, store, config, 'mlp_mean', 'cpu', tmp_path / 'original')
    original.step()
    payload = torch.load(original.save(), weights_only=True)
    del payload['config']['cold_loss_weight']
    checkpoint = tmp_path / 'legacy.pt'
    torch.save(payload, checkpoint)
    session = TensorTrainingSession(catalog, store, replace(config, cold_loss_weight=0.0),
                                    'mlp_mean', 'cpu', tmp_path / 'resumed', resume=checkpoint)
    session._ensure_order()
    selected = session.order[session.cursor:session.cursor + config.batch_size]
    model = session.model
    baseline_optimizer = torch.optim.SGD(model.parameters(), lr=0.0)
    with torch.random.fork_rng(devices=[]):
        loss, skipped, _ = warm_training_step(model, catalog, store, config, 'cpu',
                                              baseline_optimizer, selected)
        gradients = [param.grad for param in model.parameters()]
        rng = torch.get_rng_state()

    with patch.object(model.item, 'forward', wraps=model.item.forward) as forward:
        actual = session.step()
    assert forward.call_count == 2  # History and warm candidates.
    assert actual['loss'] == loss
    assert actual['skipped'] == skipped
    assert torch.equal(torch.get_rng_state(), rng)
    torch.testing.assert_close([param.grad for param in model.parameters()], gradients, rtol=0, atol=0)


def test_half_weight_adds_cold_loss_and_only_trains_non_id_cold_features(tmp_path, tensor_data):
    config, catalog, store = tensor_data
    config = replace(config, cold_loss_weight=0.5)
    session = TensorTrainingSession(catalog, store, config, 'mlp_mean', 'cpu', tmp_path / 'dual')
    session._ensure_order()
    batch, targets, positives, probability, weights = store.train_batch(
        session.order[:config.batch_size], config, 'cpu')
    model = session.model
    item = model.item
    features = batch['target_features']
    targets = targets.long()
    args = (targets, positives.allowed(targets), probability, weights, config.temperature)
    with torch.random.fork_rng(devices=[]):
        users = encode_batch(model, catalog, batch, 'cpu')
        warm_loss, skipped = corrected_loss(users, item(features), *args)
        cold_items = item(features, cold=True)
        cold_loss, _ = corrected_loss(users, cold_items, *args)
        combined = warm_loss + 0.5 * cold_loss
        # Isolate the candidate path from the shared user history item tower.
        (candidate_grad,) = torch.autograd.grad(cold_loss, cold_items, retain_graph=True)
        id_grad, *feature_grads = torch.autograd.grad(
            cold_items, (item.ids.weight, item.content[0].weight, item.authors.weight,
                         item.durations.weight, item.output[-1].weight),
            grad_outputs=candidate_grad, retain_graph=True)
        gradients = torch.autograd.grad(combined, tuple(model.parameters()), allow_unused=True)

    actual = session.step()
    assert torch.isfinite(combined)
    assert cold_loss.item() > 0
    assert actual['loss'] == pytest.approx(combined.item())
    assert actual['skipped'] == skipped
    assert torch.count_nonzero(id_grad) == 0
    assert all(torch.count_nonzero(grad) > 0 for grad in feature_grads)
    torch.testing.assert_close([param.grad for param in model.parameters()], list(gradients))


def test_load_plan_validates_cold_loss_weight(tmp_path):
    path = tmp_path / 'plan.json'
    run = dict(id='example', structure='mlp_mean', seed=42, id_min_count=5,
               precision='fp32', epochs=2, patience=1)
    path.write_text(json.dumps(dict(runs=[run])))
    assert load_plan(path, 'cpu') == [run]

    run['cold_loss_weight'] = 0.5
    path.write_text(json.dumps(dict(runs=[run])))
    assert load_plan(path, 'cpu') == [run]

    for invalid in (-0.5, '0.5', True, float('nan'), float('inf')):
        run['cold_loss_weight'] = invalid
        path.write_text(json.dumps(dict(runs=[run])))
        with pytest.raises(ValueError, match='cold_loss_weight'):
            load_plan(path, 'cpu')
