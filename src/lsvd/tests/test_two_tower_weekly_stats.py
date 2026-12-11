from dataclasses import replace
import json
import math
from unittest.mock import patch

import numpy as np
import torch

from lsvd.pre_rental_queue import load_plan
from lsvd.two_tower import Catalog, ItemTower, TowerConfig
from lsvd.two_tower_data import EventStore, synthetic
from lsvd.two_tower_tensors import TensorCatalog, TensorEventStore
from lsvd.two_tower_training import TensorTrainingSession, fit_tensor


def test_weekly_stats_only_include_strictly_earlier_weeks():
    config = TowerConfig(use_weekly_stats=True)
    catalog = Catalog(dict(item_id=np.array([10, 20, 30]), author_id=np.array([1, 1, 1]),
                           train_count=np.array([3, 3, 0]), rank=np.arange(3),
                           duration=np.full(3, 30), content=np.zeros((3, 64))), config)
    columns = dict(item=np.array([10, 10, 20, 10, 20, 20]), week=np.array([0, 1, 2, 3, 4, 24]),
                   main=np.ones(6, dtype=bool), secondary=np.ones(6, dtype=bool),
                   feedback=np.array([0, 4, 0, 4, 0, 4]), ratio=np.array([2, .5, 1, .25, .7, .8]),
                   place=np.zeros(6, dtype=np.uint8))

    def tensor_store(events):
        tensors = TensorCatalog.from_catalog(catalog)
        store = EventStore(events, [7], [0, 6])
        return TensorEventStore.from_store(store, tensors)

    store = tensor_store(columns)
    changed = {key: value.copy() for key, value in columns.items()}
    changed['main'][3:5] = False
    changed['feedback'][3:5] ^= 4
    changed['ratio'][3:5] = 0
    changed_store = tensor_store(changed)

    # Week 3 scores a week-1 candidate too. Both columns must use week 3's prefix.
    batch, *_ = store.train_batch([3, 1], config, 'cpu')
    mutated_batch, *_ = changed_store.train_batch([3, 1], config, 'cpu')
    assert [group.tolist() for group in batch['candidate_groups']] == [[1], [0]]
    for key in ('item_features', 'target_features'):
        for feature in ('item_stats', 'author_stats'):
            assert torch.equal(batch[key][feature], mutated_batch[key][feature])
    item_stats = batch['target_features']['item_stats']
    author_stats = batch['target_features']['author_stats']
    assert torch.count_nonzero(item_stats[0]) == torch.count_nonzero(author_stats[0]) == 0
    torch.testing.assert_close(item_stats[1, 0], torch.tensor([math.log(2), math.log(2), .5, .5]),
                               atol=.001, rtol=0)
    torch.testing.assert_close(author_stats[1, 0],
                               torch.tensor([math.log(3), math.log(3), 2/3, .5]),
                               atol=.001, rtol=0)
    assert torch.equal(batch['item_features']['item_stats'][0, 0], item_stats[1, 0])
    assert not torch.equal(store.catalog.features([10], weeks=4)['item_stats'],
                           changed_store.catalog.features([10], weeks=4)['item_stats'])

    validation = store.catalog.features([20, 30])
    torch.testing.assert_close(validation['item_stats'][0],
                               torch.tensor([math.log(4), math.log(4), .75, .25]),
                               atol=.001, rtol=0)
    assert torch.count_nonzero(validation['item_stats'][1]) == 0
    assert torch.equal(validation['author_stats'][0], validation['author_stats'][1])
    queries = store.query_batch(np.array([7]), config, 'cpu')
    assert torch.equal(queries['item_features']['item_stats'][0, -1], validation['item_stats'][0])


def test_weekly_stats_include_week0_for_week1_queries():
    config = TowerConfig(use_weekly_stats=True, weekly_stats_include_week0=True,
                         stats_presence_flag=True)
    catalog = Catalog(dict(item_id=np.array([10, 20]), author_id=np.array([1, 1]),
                           train_count=np.ones(2), rank=np.arange(2),
                           duration=np.full(2, 30), content=np.zeros((2, 64))), config)
    columns = dict(item=np.array([10, 20]), week=np.array([0, 1]),
                   main=np.array([False, True]), secondary=np.ones(2, dtype=bool),
                   feedback=np.array([4, 0]), ratio=np.array([.5, 2.]),
                   place=np.zeros(2, dtype=np.uint8))
    tensors = TensorCatalog.from_catalog(catalog)
    store = TensorEventStore.from_store(EventStore(columns, [7], [0, 2]), tensors)

    batch, *_ = store.train_batch([0, 1], config, 'cpu')
    item_stats = batch['target_features']['item_stats']
    author_stats = batch['target_features']['author_stats']
    assert torch.count_nonzero(item_stats[0]) == torch.count_nonzero(author_stats[0]) == 0
    torch.testing.assert_close(item_stats[1, 0], torch.tensor([math.log(2), 0., 0., .5, 1.]),
                               atol=.001, rtol=0)
    assert torch.count_nonzero(item_stats[1, 1]) == 0
    torch.testing.assert_close(author_stats[1, 1], torch.tensor([math.log(2), 0., 0., .25]),
                               atol=.001, rtol=0)
    assert torch.equal(batch['item_features']['item_stats'][1, 0], item_stats[1, 0])


def test_weekly_stats_follow_id_dropout_and_cold_mask():
    config = TowerConfig(dim=16, use_weekly_stats=True, id_dropout=.5)
    tower = ItemTower(config, id_count=2, author_count=2)
    features = dict(id_index=torch.ones(2, dtype=torch.long),
                    author_index=torch.ones(2, dtype=torch.long),
                    duration_bucket=torch.ones(2, dtype=torch.long), content=torch.zeros(2, 64),
                    item_stats=torch.ones(2, 4), author_stats=torch.full((2, 4), .5))

    with patch.object(tower.item_stats, 'forward', wraps=tower.item_stats.forward) as item, \
         patch.object(tower.author_stats, 'forward', wraps=tower.author_stats.forward) as author, \
         patch('torch.rand', return_value=torch.tensor([.25, .75])) as rand:
        tower(features)
        tower(features, cold=True)
        tower.eval()
        tower(features)

    rand.assert_called_once()
    assert torch.equal(item.call_args_list[0].args[0], torch.tensor([[0.] * 4, [1.] * 4]))
    assert torch.count_nonzero(item.call_args_list[1].args[0]) == 0
    assert torch.equal(item.call_args_list[2].args[0], features['item_stats'])
    assert all(torch.equal(call.args[0], features['author_stats']) for call in author.call_args_list)


def test_stats_dropout_masks_each_weekly_candidate_without_masking_author():
    config = TowerConfig(dim=16, use_weekly_stats=True, id_dropout=.5,
                         stats_dropout=.5, stats_presence_flag=True)
    tower = ItemTower(config, id_count=2, author_count=2)
    # Two target weeks share the same candidate IDs but have separate statistics.
    features = dict(id_index=torch.ones(1, 2, dtype=torch.long),
                    author_index=torch.ones(1, 2, dtype=torch.long),
                    duration_bucket=torch.ones(1, 2, dtype=torch.long),
                    content=torch.zeros(1, 2, 64), item_stats=torch.ones(2, 2, 5),
                    author_stats=torch.full((2, 2, 4), .5))
    draws = [torch.tensor([[.25, .75]]), torch.tensor([[.75, .25], [.75, .75]])]
    with patch.object(tower.item_stats, 'forward', wraps=tower.item_stats.forward) as item, \
         patch.object(tower.author_stats, 'forward', wraps=tower.author_stats.forward) as author, \
         patch('torch.rand', side_effect=draws) as rand:
        tower(features)
        tower(features, cold=True)
        tower.eval()
        tower(features)
        tower(features, cold=True)

    expected = torch.zeros_like(features['item_stats'])
    expected[1, 1] = 1
    assert rand.call_count == 2
    assert torch.equal(item.call_args_list[0].args[0], expected)
    assert torch.count_nonzero(item.call_args_list[1].args[0]) == 0
    assert torch.equal(item.call_args_list[2].args[0], features['item_stats'])
    assert torch.count_nonzero(item.call_args_list[3].args[0]) == 0
    assert all(torch.equal(call.args[0], features['author_stats']) for call in author.call_args_list)


def test_weekly_stats_legacy_resume_and_synthetic_train_eval(tmp_path):
    config = TowerConfig(dim=16, batch_size=16, max_history=12, epochs=1)
    catalog, store, data, _ = synthetic(config, user_count=8, item_count=900)
    tensor_catalog = TensorCatalog.from_catalog(catalog)
    tensor_store = TensorEventStore.from_store(store, tensor_catalog)
    baseline = TensorTrainingSession(tensor_catalog, tensor_store, config, 'mlp_causal',
                                     'cpu', tmp_path / 'baseline')
    baseline.step()
    checkpoint = baseline.save()
    saved = torch.load(checkpoint, weights_only=True)
    assert 'use_weekly_stats' not in saved['config']
    assert not {'stats_dropout', 'stats_presence_flag', 'weekly_stats_include_week0'} & saved['config'].keys()
    assert not any('_stats' in name for name in saved['model'])
    expected_loss = baseline.step()['loss']
    expected_rng = torch.get_rng_state()
    disabled = replace(config, use_weekly_stats=False)
    resumed = TensorTrainingSession(tensor_catalog, tensor_store, disabled, 'mlp_causal',
                                    'cpu', tmp_path / 'resumed', resume=checkpoint)
    assert resumed.step()['loss'] == expected_loss
    assert torch.equal(torch.get_rng_state(), expected_rng)
    torch.testing.assert_close(resumed.model.state_dict(), baseline.model.state_dict(),
                               rtol=0, atol=0)

    plan_path = tmp_path / 'plan.json'
    options = dict(stats_dropout=.25, stats_presence_flag=True, weekly_stats_include_week0=True)
    entries = [dict(id=structure, structure=structure, seed=42, id_min_count=5,
                    precision='fp32', epochs=1, patience=1, use_weekly_stats=True,
                    cold_loss_weight=.5, **options) for structure in ('mlp_causal', 'dcn_causal')]
    plan_path.write_text(json.dumps(dict(runs=entries)))
    enabled = replace(config, use_weekly_stats=True, cold_loss_weight=.5, **options)
    tensor_catalog = TensorCatalog.from_catalog(Catalog(catalog.columns, enabled))
    tensor_store = TensorEventStore.from_store(store, tensor_catalog)
    for run in load_plan(plan_path, 'cpu'):
        structure = run['structure']
        output = tmp_path / structure
        result = fit_tensor(tensor_catalog, tensor_store, data, enabled, structure, 'cpu',
                            output, 32, 1, 1, max_train_seconds=60)
        assert result['samples_processed'] == 32
        assert math.isfinite(result['main']['macro_capped'])
        assert math.isfinite(result['cold_main']['macro_capped'])
        trained = torch.load(output / result['best_checkpoint'], weights_only=True)
        assert trained['config']['use_weekly_stats'] is True
        assert {key: trained['config'][key] for key in options} == options
        assert {key: result['config'][key] for key in options} == options
        assert all(torch.count_nonzero(trained['optimizer']['state'][index]['exp_avg']) > 0
                   for index, name in enumerate(trained['model']) if '_stats.weight' in name)
