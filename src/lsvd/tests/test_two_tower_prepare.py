import json
from pathlib import Path
import tempfile
import unittest
import subprocess
import sys
from types import SimpleNamespace

import duckdb
import numpy as np
import pytest
import torch

from lsvd.pre_rental_queue import latest_checkpoint, load_plan, train_run
from lsvd.two_tower import TowerConfig, TwoTower
from lsvd.two_tower_data import encode_batch, synthetic
from lsvd.two_tower_prepare import build_tensor_dataset, load_tensor_dataset, main as prepare_main


def foundation_fixture(root):
    catalog, store, data, _ = synthetic(TowerConfig(), user_count=8, item_count=900)
    store.columns['place'][5] = 2
    names = dict(item='item_ids', week='weeks', place='places', main='main_positive',
                 secondary='secondary_positive', feedback='feedback_masks',
                 ratio='watch_ratios')
    store.columns['platform'] = np.resize([0, 7, 255], len(store.columns['item'])).astype(np.uint8)
    store.columns['agent'] = np.resize([0, 102], len(store.columns['item'])).astype(np.uint8)
    names.update(platform='platforms', agent='agents')
    connection = duckdb.connect()
    connection.execute('SET threads=1')
    for block in range(32):
        folder = root / 'sequences' / f'user_block={block}'
        folder.mkdir(parents=True)
        values = {target: [store.columns[source][store.offsets[block]:store.offsets[block+1]].tolist()]
                  for source, target in names.items()} if block < 8 else {
                      target: [[]] for target in names.values()}
        where = '' if block < 8 else ' WHERE FALSE'
        columns = ','.join('?::DOUBLE[] AS ' + name if name == 'watch_ratios'
                           else '?::INTEGER[] AS ' + name for name in values)
        destination = "'" + str(folder / 'users.parquet').replace("'", "''") + "'"
        connection.execute('COPY (SELECT ?::INTEGER AS user_id,' + columns
                           + where + ') TO ' + destination + ' (FORMAT PARQUET)',
                           [block, *[row[0] for row in values.values()]])
    items = {k: v for k, v in catalog.columns.items() if k != 'content'}
    items['train_interactions_rank'] = items.pop('rank')
    items['popularity_tier'] = data.items['popularity_tier']
    connection.register('items', items)
    connection.execute('COPY items TO ? (FORMAT PARQUET)', [str(root / 'items.parquet')])
    connection.close()
    arrays = root / 'arrays'
    arrays.mkdir()
    np.savez(arrays / 'queries.npz', user_id=data.user_ids)
    np.savez(arrays / 'history.npz', user_id=data.history_user_ids,
             offsets=data.history_offsets)
    np.savez(arrays / 'targets.npz', **data.targets)
    np.savez(arrays / 'items.npz', **data.items)
    np.save(arrays / 'history_items.npy', data.history_items)
    np.save(root / 'vector_ids.npy', catalog.ids)
    np.save(root / 'vectors.npy', catalog.columns['content'].astype(np.float16))
    return catalog, store


@pytest.fixture(scope='module')
def history_category_tensors(tmp_path_factory):
    root = tmp_path_factory.mktemp('history-category-tensors')
    foundation = root / 'foundation'
    foundation.mkdir()
    _, source = foundation_fixture(foundation)
    old, new = root / 'old', root / 'with-history-categories'
    build_tensor_dataset(foundation, foundation / 'vector_ids.npy', foundation / 'vectors.npy', old)
    prepare_main(['--foundation', str(foundation), '--existing-tensors', str(old),
                  '--output', str(new), '--threads', '1'])
    return old, new, source


def test_disabled_history_categories_preserve_legacy_user_vectors(history_category_tensors):
    old, new, _ = history_category_tensors
    config = TowerConfig()
    _, old_catalog, old_store, _ = load_tensor_dataset(old, config)
    _, new_catalog, new_store, _ = load_tensor_dataset(new, config)
    model = TwoTower(old_catalog, config, 'causal').eval()
    selected = np.array([0, 1, 4, 14])
    legacy = old_store.train_batch(selected, config, 'cpu')[0]
    current = new_store.train_batch(selected, config, 'cpu')[0]
    with torch.no_grad():
        user = model.user
        items = model.item(legacy['item_features'])
        valid = legacy['valid']
        events = (items + user.feedback(legacy['feedback']) + user.ratio(legacy['ratio'])
                  + user.place(legacy['place']) + user.position(torch.arange(items.shape[1]))
                  + user.gap(legacy['gap'])) * valid.unsqueeze(-1)
        expected = torch.nn.functional.normalize(
            events.sum(1) / valid.sum(1, keepdim=True).clamp_min(1), dim=-1)
        for catalog, batch in [(old_catalog, legacy), (new_catalog, current)]:
            torch.testing.assert_close(encode_batch(model, catalog, batch, 'cpu'),
                                       expected, rtol=0, atol=0)
    with pytest.raises(ValueError, match=r'lsvd.two_tower_prepare.*--existing-tensors'):
        load_tensor_dataset(old, TowerConfig(history_platform_agent=True))


def test_enabled_history_categories_ignore_target_and_query_cutoff_rows(history_category_tensors):
    _, new, source = history_category_tensors
    config = TowerConfig(history_platform_agent=True)
    arrays, catalog, store, _ = load_tensor_dataset(new, config)
    for name in ('platform', 'agent'):
        np.testing.assert_array_equal(arrays['event_' + name], source.columns[name])
    model = TwoTower(catalog, config, 'causal').eval()
    selected = np.array([0, 1, 4])

    def vectors():
        train = store.train_batch(selected, config, 'cpu')[0]
        query = store.query_batch(np.array([0]), config, 'cpu')
        with torch.no_grad():
            return encode_batch(model, catalog, train, 'cpu'), encode_batch(model, catalog, query, 'cpu')

    before_train, before_query = vectors()
    target = int(store.samples[1])
    original = {name: int(arrays['event_' + name][target]) for name in ('platform', 'agent')}
    for name, replacement in [('platform', 255), ('agent', 0)]:
        arrays['event_' + name][target] = replacement
    after_train, _ = vectors()
    torch.testing.assert_close(after_train[:2], before_train[:2], rtol=0, atol=0)
    assert not torch.allclose(after_train[2], before_train[2])

    cutoff = int(store.offsets[1])
    for name, value in original.items():
        column = arrays['event_' + name]
        column[target] = value
        column[cutoff] = next(value for value in catalog.history_categories[name] if value != column[cutoff])
    _, after_query = vectors()
    torch.testing.assert_close(after_query, before_query, rtol=0, atol=0)


def test_history_platform_changes_user_vector(history_category_tensors):
    _, new, _ = history_category_tensors
    config = TowerConfig(history_platform_agent=True)
    arrays, catalog, store, _ = load_tensor_dataset(new, config)
    model = TwoTower(catalog, config).eval()
    selected = np.array([1])
    with torch.no_grad():
        before = encode_batch(model, catalog, store.train_batch(selected, config, 'cpu')[0], 'cpu')
        for name, replacement in [('platform', 255), ('agent', 102)]:
            assert getattr(model.user, name).num_embeddings == len(catalog.history_categories[name]) + 1
            original = int(arrays['event_' + name][0])
            arrays['event_' + name][0] = replacement
            after = encode_batch(model, catalog, store.train_batch(selected, config, 'cpu')[0], 'cpu')
            assert not torch.allclose(after, before)
            arrays['event_' + name][0] = original


class PreparationTests(unittest.TestCase):
    def test_columnwise_build_preserves_all_place_positives_and_source_hashes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / 'source'
            root.mkdir()
            catalog, store = foundation_fixture(root)
            output = Path(folder) / 'tensors'
            manifest = build_tensor_dataset(root, root / 'vector_ids.npy',
                                            root / 'vectors.npy', output)
            self.assertEqual(manifest['counts']['training_events'], 320)
            self.assertEqual(manifest['counts']['training_targets'], 319)
            self.assertEqual(manifest['counts']['all_place_positives'], 320)
            arrays, loaded_catalog, loaded_store, data = load_tensor_dataset(
                output, TowerConfig()
            )
            self.assertEqual(arrays['event_item'].dtype, np.dtype('int32'))
            self.assertEqual(arrays['event_week'].dtype, np.dtype('uint8'))
            self.assertEqual(arrays['event_ratio'].dtype, np.dtype('float32'))
            self.assertEqual(arrays['target_weight'].dtype, np.dtype('float16'))
            self.assertEqual(arrays['positive_keys'].shape, (320,))
            self.assertTrue(np.all(np.diff(arrays['positive_keys']) > 0))
            np.testing.assert_array_equal(arrays['event_catalog_row'],
                                          catalog.rows(store.columns['item']))
            for value in manifest['arrays'].values():
                self.assertEqual(len(value['sha256']), 64)
                self.assertIn('dtype', value)
                self.assertIn('shape', value)
            self.assertGreaterEqual(len(manifest['sources']), 39)
            self.assertEqual(len(data.user_ids), 8)
            self.assertEqual(len(loaded_catalog.ids), 900)
            self.assertEqual(len(loaded_store.samples), 319)
            with self.assertRaises(FileExistsError):
                build_tensor_dataset(root, root / 'vector_ids.npy',
                                     root / 'vectors.npy', output)

    def test_tensor_entry_runs_real_dry_forward_and_finite_training(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder) / 'source'
            root.mkdir()
            foundation_fixture(root)
            tensors = Path(folder) / 'tensors'
            build_tensor_dataset(root, root / 'vector_ids.npy', root / 'vectors.npy', tensors)
            common = [sys.executable, '-m', 'lsvd.two_tower_run', 'tensors',
                      '--tensor-dataset', str(tensors), '--structures', 'mlp_mean',
                      '--batch-size', '8', '--threads', '1', '--max-train-samples', '64']
            dry = subprocess.run([*common, '--output', str(Path(folder) / 'dry'), '--dry-run'],
                                  capture_output=True, text=True)
            self.assertEqual(dry.returncode, 0, dry.stderr)
            self.assertTrue((Path(folder) / 'dry/dry_run.json').exists())
            trained = subprocess.run([*common, '--output', str(Path(folder) / 'finite'),
                                      '--max-train-steps', '2'], capture_output=True, text=True)
            self.assertEqual(trained.returncode, 0, trained.stderr)
            record = json.loads((Path(folder) / 'finite/tensor_summary.json').read_text())
            self.assertEqual(record['models'][0]['steps'], 2)


def test_user_weight_alpha_runs_from_queue_plan_on_existing_tensor_format(tmp_path):
    root = tmp_path / 'source'
    root.mkdir()
    foundation_fixture(root)
    tensors = tmp_path / 'tensors'
    build_tensor_dataset(root, root / 'vector_ids.npy', root / 'vectors.npy', tensors)
    plan = tmp_path / 'plan.json'
    plan.write_text(json.dumps(dict(runs=[dict(id='weighted', structure='mlp_mean', seed=42,
        id_min_count=5, precision='fp32', epochs=1, patience=1, user_weight_alpha=0.5)])))
    run, = load_plan(plan, 'cpu')
    run_root = tmp_path / run['id']
    args = SimpleNamespace(dataset=tensors, data_placement='cpu', device='cpu', checkpoint_every=1)
    progress = SimpleNamespace(detail={}, update_session=lambda session, phase: session.global_step == 1)
    assert train_run(args, run, run_root, run_root / 'attempt-000001', progress,
                     dict(data_sha256='fixture')) == ('paused', None)
    saved = torch.load(latest_checkpoint(run_root), weights_only=True)
    assert saved['config']['user_weight_alpha'] == 0.5
    assert np.isfinite(saved['training_state']['records'][0]['loss'])


if __name__ == '__main__':
    unittest.main()
