from dataclasses import replace

import numpy as np
import pytest
import torch

from lsvd.two_tower import Catalog, TowerConfig
from lsvd.two_tower_data import EventStore
from lsvd.two_tower_run import fit
from lsvd.two_tower_tensors import TensorCatalog, TensorEventStore


def stores(config):
    catalog = Catalog(dict(item_id=np.arange(10, 80, 10), train_count=np.full(7, 5),
                           author_id=np.ones(7), duration=np.full(7, 30),
                           rank=np.arange(7), content=np.zeros((7, 64))), config)
    columns = dict(item=np.array([10, 20, 30, 40, 10, 50, 60, 70]), week=np.arange(8),
                   place=np.array([0, 1, 2, 1, 0, 1, 0, 2]),
                   main=np.array([1, 0, 1, 0, 1, 1, 0, 1], dtype=bool),
                   secondary=np.array([1, 1, 0, 0, 0, 0, 1, 0], dtype=bool),
                   feedback=np.zeros(8, dtype=np.int16), ratio=np.zeros(8))
    events = EventStore(columns, [7, 11, 45], [0, 4, 7, 8], catalog=catalog)
    return events, TensorEventStore.from_store(events, TensorCatalog.from_catalog(catalog))


def test_zero_alpha_keeps_existing_weights_and_legacy_fit_rejects_nonzero(tmp_path):
    config = TowerConfig()
    events, tensors = stores(config)
    selected = [4, 0, 3, 1, 2]
    legacy = events.train_batch(selected, config, 'cpu')[-1]
    weights = tensors.train_batch(selected, config, 'cpu')[-1]
    assert torch.equal(weights, torch.from_numpy(legacy))
    assert 'user_weight_alpha' not in config.to_dict()

    output = tmp_path / 'legacy'
    with pytest.raises(ValueError, match='user_weight_alpha requires tensor training'):
        fit(events.catalog, events, None, replace(config, user_weight_alpha=1.0),
            'mlp_mean', 'cpu', output, 0, 1, 0)
    assert not output.exists()


def test_inverse_user_activity_normalizes_natural_rows_and_keeps_sampling():
    config = TowerConfig(user_weight_alpha=1.0, mns_negatives=8, corrected_logq=True)
    _, tensors = stores(config)
    baseline = replace(config, user_weight_alpha=0.0)
    base_weights = torch.tensor([1., .25, 1., 1., .25])
    weighted = torch.empty_like(base_weights)
    # Shuffled, partial batches still use natural target counts of 2 and 3.
    for selected in ([4, 0, 2], [3, 1]):
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            base_batch, base_ids, _, base_q, _ = tensors.train_batch(selected, baseline, 'cpu')
            torch.manual_seed(42)
            batch, ids, _, q, weights = tensors.train_batch(selected, config, 'cpu')
        assert ids.tolist() == base_ids.tolist()
        torch.testing.assert_close(q, base_q)
        torch.testing.assert_close(batch['uniform_expected_count'], base_batch['uniform_expected_count'])
        weighted[selected] = weights

    multipliers = weighted / base_weights
    torch.testing.assert_close(multipliers, torch.tensor([5 / 4, 5 / 4, 5 / 6, 5 / 6, 5 / 6]))
    torch.testing.assert_close(multipliers.mean(), torch.tensor(1.))
    per_user_total = torch.stack([weighted[:2].sum() / base_weights[:2].mean(),
                                  weighted[2:].sum() / base_weights[2:].mean()])
    torch.testing.assert_close(per_user_total, torch.tensor([2.5, 2.5]))
