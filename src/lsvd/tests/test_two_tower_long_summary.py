from dataclasses import replace
import json

import numpy as np
import pytest
import torch
from torch.nn import functional as F

from lsvd.pre_rental_queue import load_plan
from lsvd.two_tower import Catalog, TowerConfig, TwoTower
from lsvd.two_tower_data import EventStore, encode_batch
from lsvd.two_tower_long_summary import WeeklyHistorySummary
from lsvd.two_tower_tensors import TensorCatalog, TensorEventStore


def history(config, *, tensor=True, changed=()):
    # Positions 3..8 share a week. At target 7 the short window is [5, 7),
    # so the summary excludes that week entirely.
    weeks = np.array([0, 4, 4, 7, 7, 7, 7, 7, 7, 9, 9, 9])
    n = len(weeks)
    catalog = Catalog(dict(item_id=np.arange(n), author_id=np.zeros(n),
                           rank=np.arange(n), train_count=np.ones(n), duration=np.full(n, 30),
                           content=np.eye(n, 64, dtype=np.float32)), config)
    events = dict(week=weeks, item=np.arange(n), place=np.zeros(n, dtype=int),
                  feedback=np.arange(n), ratio=np.arange(n, dtype=np.float32) / 2,
                  main=np.ones(n, dtype=bool), secondary=np.zeros(n, dtype=bool))
    for pos in changed:
        events['feedback'][pos] ^= 511
        events['item'][pos] = n - 1
        events['ratio'][pos] += 10
    store = EventStore(events, [10, 20], [0, 10, n], catalog=catalog)
    if tensor:
        catalog = TensorCatalog.from_catalog(catalog)
        store = TensorEventStore.from_store(store, catalog)
    return catalog, store


def test_disabled_summary_preserves_previous_user_vector_and_config(tmp_path):
    config = TowerConfig(dim=8, max_history=2, dropout=0)
    catalog, store = history(config)
    model = TwoTower(catalog, config, 'causal').eval()
    model.user.gate.data.fill_(.5)
    batch = store.query_batch(np.array([10, 20, 30]), config, 'cpu')
    items = model.item(batch['item_features'])
    valid = batch['valid'][..., None]
    x = model.user.events(items, batch, batch['valid'])
    hidden = model.user.encode(items, batch, batch['valid'])
    count = valid.sum(1).clamp_min(1)
    previous = F.normalize(x.sum(1) / count + .5 * (model.user.residual_norm(hidden) * valid).sum(1) / count)
    torch.testing.assert_close(encode_batch(model, catalog, batch, 'cpu'), previous, rtol=0, atol=0)
    assert {'long_summary_blocks', 'long_short_gate'}.isdisjoint(config.to_dict())

    run = dict(id='weekly-history', structure='mlp_causal', epochs=1, patience=1,
               seed=42, precision='fp32', id_min_count=5, long_summary_blocks=2, long_short_gate=True)
    plan = tmp_path / 'plan.json'
    plan.write_text(json.dumps(dict(runs=[run])))
    assert load_plan(plan, 'cpu') == [run]
    with pytest.raises(ValueError, match='long_short_gate'):
        replace(config, long_short_gate=True)


def test_packed_window_cannot_use_long_summary():
    with pytest.raises(ValueError, match=r'packed_window cannot be combined with long_summary_blocks > 0'):
        TowerConfig(packed_window=True, long_summary_blocks=1)


def test_summary_week_means_and_truncation_match_train_and_query_cutoffs():
    config = TowerConfig(dim=8, max_history=2, long_summary_blocks=2)
    for tensor in (True, False):
        catalog, store = history(config, tensor=tensor)
        batch, *_ = store.train_batch([7, 10], config, 'cpu')
        query = store.query_batch(np.array([10, 20, 30]), config, 'cpu')
        boundary = store.query_batch(np.array([10, 20, 30]), replace(config, max_history=1), 'cpu')
        for sample, groups, gaps in ((batch, [[0], [1, 2]], [8, 4]),
                                     (query, [[0], [1, 2]], [26, 22]),
                                     (boundary, [[1, 2], [3, 4, 5, 6, 7, 8]], [22, 19])):
            assert sample['summary_gap'][0].tolist() == gaps
            assert not sample['summary_gap'][1:].any()
            assert not sample['summary_features'][1:].any()
            for block, rows in enumerate(groups):
                rows = np.array(rows)
                expected = np.r_[catalog.columns['content'][rows].mean(0),
                                 ((rows[:, None] >> np.arange(9)) & 1).mean(0),
                                 rows.mean() / 2, np.log1p(len(rows))]
                torch.testing.assert_close(sample['summary_features'][0, block],
                                           torch.as_tensor(expected).float())

    # Swapping the two weekly means keeps the pooled sum fixed. Only attention
    # can distinguish which weekly features belong to which gap.
    torch.manual_seed(42)
    model = TwoTower(catalog, config, 'causal').eval()
    swapped = dict(batch, summary_features=batch['summary_features'].flip(1))
    with torch.no_grad():
        before = encode_batch(model, catalog, batch, 'cpu')
        torch.testing.assert_close(before, encode_batch(model, catalog, swapped, 'cpu'))
        model.user.gate.fill_(.5)
        assert not torch.allclose(encode_batch(model, catalog, batch, 'cpu'),
                                  encode_batch(model, catalog, swapped, 'cpu'))


def test_vectorized_summary_matches_reference_loop():
    rng = np.random.default_rng(42)
    user_weeks = [np.repeat(np.sort(rng.choice(25, size=week_count, replace=False)),
                            rng.integers(1, 9, size=week_count))
                  for week_count in rng.integers(1, 13, size=32)]
    offsets = np.r_[0, np.cumsum([len(weeks) for weeks in user_weeks])]
    weeks = np.concatenate(user_weeks).astype(np.uint8)
    items = rng.integers(0, 40, size=len(weeks))
    feedback = rng.integers(0, 512, size=len(weeks))
    ratios = rng.random(len(weeks), dtype=np.float32)
    content = rng.random((40, 64), dtype=np.float32)
    catalog = Catalog(dict(item_id=np.arange(40), author_id=np.zeros(40), rank=np.arange(40),
                           train_count=np.ones(40), duration=np.full(40, 30), content=content), TowerConfig())
    summary = WeeklyHistorySummary(dict(week=weeks, catalog_row=items, feedback=feedback, ratio=ratios),
                                   offsets, catalog)
    users = rng.integers(0, len(user_weeks), size=160)
    cutoffs = rng.integers(offsets[users], offsets[users + 1])
    cutoffs[::4] = offsets[users[::4]]
    reference_weeks = weeks[cutoffs].copy()
    reference_weeks[1::4] = 55
    blocks = 4
    expected = []
    for user, cutoff, reference_week in zip(users, cutoffs, reference_weeks):
        complete = []
        for week in np.unique(user_weeks[user]):
            rows = offsets[user] + np.flatnonzero(user_weeks[user] == week)
            if rows[-1] < cutoff:
                features = np.r_[content[items[rows]].mean(0),
                                 ((feedback[rows, None] >> np.arange(9)) & 1).mean(0),
                                 ratios[rows].mean(), np.log1p(len(rows))]
                complete.append((features, np.clip(int(reference_week) - week, 0, 26) + 1))
        expected.append(complete[-blocks:])

    width = max(map(len, expected))
    features = torch.zeros((len(users), width, 75), dtype=torch.float32)
    gaps = torch.zeros((len(users), width), dtype=torch.int64)
    for row, complete in enumerate(expected):
        for slot, (values, gap) in enumerate(complete):
            features[row, slot] = torch.from_numpy(values).float()
            gaps[row, slot] = int(gap)
    actual = summary.batch(users, cutoffs, reference_weeks, blocks, 'cpu')
    assert actual.keys() == {'summary_features', 'summary_gap'}
    torch.testing.assert_close(actual['summary_features'], features)
    torch.testing.assert_close(actual['summary_gap'], gaps)


def test_old_events_change_user_vector_but_target_and_future_do_not():
    config = TowerConfig(dim=8, max_history=2, long_summary_blocks=1, dropout=0)
    for tensor in (True, False):
        for gate in (False, True):
            current = replace(config, long_short_gate=gate)
            catalog, _ = history(current, tensor=tensor)
            model = TwoTower(catalog, current, 'causal').eval()
            model.user.gate.data.fill_(.5)

            def vector(changed):
                catalog, store = history(current, tensor=tensor, changed=changed)
                batch, *_ = store.train_batch([7, 8, 10], current, 'cpu')
                return encode_batch(model, catalog, batch, 'cpu')

            original = vector([])
            torch.testing.assert_close(original[0], vector([7, 8, 9])[0])
            torch.testing.assert_close(original[0], vector([3, 4])[0])
            torch.testing.assert_close(original[0], vector([0])[0])
            assert not torch.allclose(original[0], vector([1])[0])
            assert torch.count_nonzero(original[2]) == 0
            original[0, 0].backward()
            assert model.user.summary_content.weight.grad.abs().sum() > 0
            if gate:
                assert model.user.long_short_gate.weight.grad.abs().sum() > 0
