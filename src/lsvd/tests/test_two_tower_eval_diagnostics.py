from dataclasses import replace
import json
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import torch

from lsvd.two_tower import TowerConfig, TwoTower
from lsvd.two_tower_data import synthetic
from lsvd.two_tower_prepare import build_tensor_dataset, load_tensor_dataset, sha256_file
from lsvd.two_tower_retrieval import activity_group_indices, retrieve
from lsvd.two_tower_run import evaluate_model
from lsvd.tests.test_two_tower_prepare import foundation_fixture


def test_activity_boundaries_count_each_target_row_once_before_caps():
    counts = [0, 1, 64, 65, 512, 513, 2048, 2049]
    events = []
    offsets = [0]
    for count in counts:
        # A row hitting both rulers is one natural target, like user_weight_alpha counts it.
        events.extend([(0, 0, True, True)] * (count // 2))
        events.extend([(24, 1, False, True)] * (count - count // 2))
        events.extend([(0, 2, True, True), (25, 0, True, True), (24, 1, False, False)])
        offsets.append(len(events))
    columns = {name: np.asarray(values, dtype=dtype) for name, values, dtype in
               zip(('week', 'place', 'main', 'secondary'), zip(*events), (int, int, bool, bool))}
    store = SimpleNamespace(user_ids=np.arange(len(counts)), offsets=np.array(offsets), columns=columns)
    data = SimpleNamespace(user_ids=np.arange(len(counts) + 1), history_user_ids=store.user_ids)
    assert activity_group_indices(store, data).tolist() == [0, 1, 1, 2, 2, 3, 3, 4, 0]


def test_extra_diagnostics_preserve_old_metrics_and_replay_offline(tmp_path):
    source = tmp_path / 'source'
    source.mkdir()
    foundation_fixture(source)
    run = tmp_path / 'run'
    dataset = run / 'tensors'
    build_tensor_dataset(source, source / 'vector_ids.npy', source / 'vectors.npy', dataset)
    # The stored checkpoint uses the old config shape and has no new diagnostic fields.
    config = TowerConfig()
    _, catalog, store, data = load_tensor_dataset(dataset, config)
    torch.manual_seed(42)
    model = TwoTower(catalog, config)
    best = run / 'best.pt'
    torch.save(dict(model=model.state_dict(), config=config.to_dict(), structure='mlp_mean',
                    training_state=dict(data_identity=sha256_file(dataset / 'manifest.json'))), best)
    summaries = []
    for enabled in (False, True):
        model.config = replace(config, eval_extra_diagnostics=enabled, ann_exact_users=5)
        output = tmp_path / str(enabled)
        output.mkdir()
        summaries.append(evaluate_model(model, catalog, store, data, 'mlp_mean', 'cpu',
                                        output, [dict(samples=100, training_seconds=1)],
                                        best, replicates=8))
    baseline, extended = summaries
    keys = ('activity_groups', 'cold_activity_groups', 'ann_exact_overlap')
    assert set(extended) - set(baseline) == set(keys)
    for key in ('main', 'groups', 'cold_main', 'cold_groups'):
        assert extended[key] == baseline[key]
    for group_key, main_key in (('activity_groups', 'main'), ('cold_activity_groups', 'cold_main')):
        groups = extended[group_key]
        assert [row['n_queries'] for row in groups] == [0, 8, 0, 0, 0]
        for field in ('n_users', 'n_targets', 'hits', 'macro_capped'):
            assert groups[1][field] == extended[main_key][field]
        np.testing.assert_allclose(groups[1]['macro_ci95'], extended[main_key]['macro_ci95'])

    assert json.loads((tmp_path / 'True/model_summary.json').read_text()) == extended
    offline = tmp_path / 'diagnostics.json'
    subprocess.run([sys.executable, '-m', 'lsvd.two_tower_eval_diagnostics', '--run', str(run),
                    '--output', str(offline), '--replicates', '8', '--threads', '1',
                    '--ann-exact-users', '5'], check=True, capture_output=True, text=True)
    replay = json.loads(offline.read_text())
    assert set(replay) == set(keys)
    with np.load(tmp_path / 'True/per_query_hits.npz') as online, np.load(
        offline.with_name('per_query_hits.npz')
    ) as replay_hits:
        assert set(online.files) == set(replay_hits.files)
        for key in online.files:
            np.testing.assert_array_equal(online[key], replay_hits[key])
    for key in keys[:2]:
        assert replay[key] == extended[key]
    for path in ('main', 'cold'):
        expected = extended['ann_exact_overlap'][path]
        assert {k: v for k, v in replay['ann_exact_overlap'][path].items() if k != 'seconds'} == {
            k: v for k, v in expected.items() if k != 'seconds'
        }
        assert expected['sampled_users'] == 5


def test_only_top200_exact_audit_skips_zero_queries_in_both_paths():
    config = TowerConfig()
    catalog, store, data, _ = synthetic(config, user_count=4, item_count=900)
    data = replace(data, user_ids=np.array([0, 1, 2, 7]))  # user 7 has no training history
    model = TwoTower(catalog, config)
    for cold in (False, True):
        predictions, details = retrieve(model, catalog, store, data, 'cpu', cold=cold,
                                        nlist=1, ann_exact_users=100)
        assert predictions[7] == []
        assert details['empty_queries'] == 1
        # 2ff365b compared the empty IVF list with a hash-ranked exact list for user 7.
        legacy_overlaps = [1.0, 1.0, 1.0, 0.0]
        assert np.mean(details['exact_top1000_overlap']) == np.mean(legacy_overlaps)
        audit = details['ann_exact_overlap']
        assert (audit['sampled_users'], audit['compared_users'], audit['zero_queries_skipped']) == (4, 3, 1)
        assert [audit[key] for key in ('mean', 'p10', 'p50', 'p90')] == [1.0] * 4
