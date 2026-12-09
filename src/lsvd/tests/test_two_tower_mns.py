import json
import math

import numpy as np
import torch
from torch.nn import functional as F

from lsvd.pre_rental_queue import load_plan
from lsvd.two_tower import Catalog, TowerConfig, corrected_loss
from lsvd.two_tower_data import EventStore, encode_batch, synthetic
from lsvd.two_tower_tensors import PositiveIndex, TensorCatalog, TensorEventStore
from lsvd.two_tower_training import TensorTrainingSession, fit_tensor


def test_mns_draws_only_id_supported_positives_and_corrects_allowed_negatives():
    config = TowerConfig(mns_negatives=32)
    catalog = Catalog(dict(item_id=np.arange(10, 61, 10), train_count=np.array([5, 4, 5, 6, 0, 7]),
                           author_id=np.ones(6), duration=np.full(6, 30), rank=np.arange(6),
                           content=np.zeros((6, 64))), config)
    columns = dict(item=np.array([10, 40, 30, 20, 60]), week=np.arange(5),
                   place=np.array([0, 2, 0, 0, 0]),
                   main=np.array([True, False, False, True, True]),
                   secondary=np.array([False, True, False, False, False]),
                   feedback=np.zeros(5, dtype=np.int16), ratio=np.zeros(5))
    events = EventStore(columns, [7, 9], [0, 3, 5], catalog=catalog)
    tensors = TensorEventStore.from_store(events, TensorCatalog.from_catalog(catalog))
    for store in (events, tensors):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(2)
            batch, ids, positives, q, weights = store.train_batch([0, 1], config, 'cpu')
        ids, q, weights = map(torch.as_tensor, (ids, q, weights))
        assert ids[:2].tolist() == [10, 20]
        assert len(ids) == 34
        assert set(ids[2:].tolist()) == {10, 40, 60}
        # Item 40 is a secondary positive outside the target places, so only uniform draws reach it.
        assert torch.all(q[ids == 40] == 0)
        expected_mask = torch.stack(((ids == 20) | (ids == 60), (ids == 10) | (ids == 40)))
        expected_mask.fill_diagonal_(True)
        if isinstance(positives, list):
            positives = PositiveIndex.from_sets(positives).batch(torch.arange(2))
        assert torch.equal(positives.allowed(ids), expected_mask)

        labels = torch.arange(2)
        users = torch.eye(2)
        items = F.normalize(torch.stack((ids.float(), torch.ones(len(ids))), dim=1))
        raw_scores = users @ items.T / config.temperature
        expected_count = 2 * q + torch.isin(ids, torch.tensor([10, 40, 60])) * (32 / 3)
        scores = (raw_scores - expected_count.log()).masked_fill(~expected_mask, -torch.inf)
        scores[labels, labels] = raw_scores[labels, labels]
        expected = F.cross_entropy(scores, labels)
        loss, skipped = corrected_loss(users, items, ids, positives, q, weights, config.temperature,
                                       uniform_expected_count=batch['uniform_expected_count'])
        assert skipped == 0
        torch.testing.assert_close(loss, expected)

        scores = raw_scores[:, :2] - (2 * q[:2]).log()
        scores[labels, labels] = raw_scores[labels, labels]
        loss, skipped = corrected_loss(users, items[:2], ids[:2], expected_mask[:, :2],
                                       q[:2], weights, config.temperature, corrected_logq=True)
        assert skipped == 0
        torch.testing.assert_close(loss, F.cross_entropy(scores, labels))


def test_default_matches_legacy_loss_and_checkpoint_resume_bit_for_bit(tmp_path):
    config = TowerConfig(dim=16, max_history=12, batch_size=16, mns_negatives=0, corrected_logq=False)
    catalog, events, _, _ = synthetic(config, user_count=8, item_count=900)
    catalog = TensorCatalog.from_catalog(catalog)
    store = TensorEventStore.from_store(events, catalog)
    original = TensorTrainingSession(catalog, store, config, 'mlp_causal', 'cpu', tmp_path / 'original')
    original.step()
    checkpoint = original.save()
    saved = torch.load(checkpoint, weights_only=True)
    assert {'mns_negatives', 'corrected_logq'}.isdisjoint(saved['config'])

    selected = original.order[original.cursor:original.cursor + config.batch_size]
    model = original.model
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        batch, ids, positives, q, weights = store.train_batch(selected, config, 'cpu')
        users = F.normalize(encode_batch(model, catalog, batch, 'cpu').float(), dim=-1)
        items = F.normalize(model.item(batch['target_features']).float(), dim=-1)
        scores = users @ items.T / config.temperature - q.log()[None, :]
        mask = positives.allowed(ids)
        valid = mask.sum(1) > 1
        losses = F.cross_entropy(scores.masked_fill(~mask, -torch.inf)[valid],
                                 torch.arange(len(ids))[valid], reduction='none')
        legacy_loss = float((losses * weights[valid]).sum() / weights[valid].sum())
    expected = original.step()
    expected_rng = torch.get_rng_state()
    resumed = TensorTrainingSession(catalog, store, config, 'mlp_causal', 'cpu',
                                    tmp_path / 'resumed', resume=checkpoint)
    actual = resumed.step()
    assert legacy_loss.hex() == expected['loss'].hex() == actual['loss'].hex()
    assert actual['skipped'] == expected['skipped']
    assert torch.equal(expected_rng, torch.get_rng_state())
    torch.testing.assert_close(resumed.model.state_dict(), original.model.state_dict(), rtol=0, atol=0)
    torch.testing.assert_close(resumed.optimizer.state_dict(), original.optimizer.state_dict(), rtol=0, atol=0)


def test_mns_with_weekly_stats_and_cold_supervision_trains_both_causal_towers(tmp_path):
    plan = tmp_path / 'plan.json'
    runs = [dict(id=structure, structure=structure, seed=42, id_min_count=5, precision='fp32',
                 epochs=1, patience=1, mns_negatives=12, corrected_logq=True,
                 cold_loss_weight=.5, use_weekly_stats=True)
            for structure in ('mlp_causal', 'dcn_causal')]
    plan.write_text(json.dumps(dict(runs=runs)))
    for run in load_plan(plan, 'cpu'):
        config = TowerConfig(dim=16, batch_size=16, max_history=12, epochs=run['epochs'],
                             mns_negatives=run['mns_negatives'], corrected_logq=run['corrected_logq'],
                             cold_loss_weight=run['cold_loss_weight'], use_weekly_stats=run['use_weekly_stats'])
        catalog, events, data, _ = synthetic(config, user_count=8, item_count=900)
        catalog = TensorCatalog.from_catalog(catalog)
        store = TensorEventStore.from_store(events, catalog)
        output = tmp_path / run['id']
        result = fit_tensor(catalog, store, data, config, run['structure'], 'cpu',
                            output, 32, 1, 1, max_train_seconds=60)
        assert result['samples_processed'] == 32
        assert math.isfinite(result['cold_main']['macro_capped'])
        saved = torch.load(output / result['best_checkpoint'], weights_only=True)
        assert saved['config']['mns_negatives'] == 12
        assert saved['config']['corrected_logq'] is True
        records = saved['training_state']['records']
        assert all(math.isfinite(row['loss']) and row['skipped'] == 0 for row in records)
        trained = {'item.content.0.weight', 'item.item_stats.weight', 'item.author_stats.weight',
                   'user.feedback.weight'}
        if run['structure'] == 'dcn_causal':
            trained.add('item.cross.0.weight')
        for name in trained:
            index = list(saved['model']).index(name)
            momentum = saved['optimizer']['state'][index]['exp_avg']
            assert torch.isfinite(momentum).all() and torch.count_nonzero(momentum) > 0
