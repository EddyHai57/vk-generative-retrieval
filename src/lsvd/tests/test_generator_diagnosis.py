from dataclasses import asdict
import json
import subprocess
import sys

import numpy as np
import pytest
import torch

from lsvd.generator_data import GeneratorData, export_item_vectors, prepare_sid_bundle
from lsvd.generator_decode import DecodeConfig
from lsvd.generator_diagnosis import SliceTotals
from lsvd.generator_eval import decode_batches, rank_inputs
from lsvd.generator_model import GeneratorConfig, GeneratorModel
from lsvd.generator_training import external_query, fixed_hash_users, make_ranker
from lsvd.two_tower_data import subset_evaluation
from lsvd.two_tower_prepare import sha256_file
from test_generator_data import inputs


@pytest.fixture(scope='module')
def diagnosis_run(inputs):
    root, tensors, source, external, _, _, _ = inputs
    torch.set_num_threads(1)
    sid, vectors, output = (root / name for name in ('diagnosis-sid', 'diagnosis-vectors', 'diagnosis'))
    prepare_sid_bundle(source, tensors, sid)
    export_item_vectors(tensors, external, vectors)
    dataset = GeneratorData(tensors, sid, vectors, max_history=3)
    config = GeneratorConfig(history_mode='event_no_feedback', shared_head=False, size=8,
                             vector_dim=dataset.vectors.full.shape[1], d_model=8, heads=2,
                             head_dim=4, encoder_layers=1, decoder_layers=1, ff=16, max_history=3)
    model = GeneratorModel(config, input_norm=True)
    checkpoint = root / 'generator.pt'
    torch.save(dict(config=asdict(config), model=model.state_dict(),
                    training_state={'input_norm': True}), checkpoint)
    settings = DecodeConfig(beam_widths=(8, 64, 512), k=200, candidate_budget=230)
    digest = sha256_file(external)
    result = subprocess.run([
        sys.executable, '-B', '-m', 'lsvd.generator_diagnosis', '--dataset', str(tensors),
        '--sid', str(sid), '--sid-sha256', dataset.sid.sha256, '--item-vectors', str(vectors),
        '--item-vectors-sha256', dataset.vectors.sha256, '--checkpoint', str(checkpoint),
        '--external-checkpoint', str(external), '--external-checkpoint-sha256', digest,
        '--output', str(output), '--sample-users', '3', '--beam-widths', '8', '64', '512',
        '--candidate-budget', '230', '--query-batch-size', '2', '--ranking-workers', '2',
        '--threads', '2',
    ], capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    data = subset_evaluation(dataset.evaluation, fixed_hash_users(dataset.evaluation, limit=3))
    scorer = external_query(tensors, external, 'cpu', checkpoint_sha256=digest, vectors=dataset.vectors)
    summary = json.loads((output / 'diagnosis_summary.json').read_text())
    return dataset, data, model, scorer, settings, output, summary


def test_cli_diagnoses_sampled_week25_queries(diagnosis_run):
    _, data, _, _, _, _, summary = diagnosis_run
    assert summary['validation_week'] == 25
    assert summary['queries'] == summary['usable_queries'] == 3
    assert summary['history_mode'] == 'event_no_feedback'
    assert summary['input_norm'] is True
    splits = summary['splits']
    assert set(splits) == {'all', 'global_new_proxy', 'locally_unseen_only',
                           'head', 'mid', 'tail', 'unseen'}
    main = data.targets['main_positive'] & (data.targets['place'] <= 1)
    all_targets = int(main.sum())
    assert all_targets > 0
    assert splits['all']['n_targets'] == all_targets
    assert sum(splits[band]['n_targets'] for band in ('head', 'mid', 'tail', 'unseen')) == all_targets
    assert splits['all']['beam_survival'] == {'level_1': 1., 'level_2': 1., 'level_3': 1.}
    assert splits['all']['first_prune_depth'] == {'1': 0, '2': 0, '3': 0, 'survived': all_targets}
    for split in splits.values():
        if split['n_targets']:
            assert split['beam_oracle@200'] >= split['oracle@200'] >= split['full_sid_recall@200']


def test_cache_schema_scores_and_full_sid_order(diagnosis_run):
    dataset, data, model, scorer, settings, output, summary = diagnosis_run
    ranker = make_ranker(dataset, settings)
    batches = decode_batches(model, dataset, data, settings, 'cpu', external_query=scorer,
                             query_batch_size=2)
    dtypes = dict(user_ids=np.int32, offsets=np.int32, item_ids=np.int32, beam_logp=np.float16,
                  dcn_scores=np.float16, popularity=np.int32, is_seen_item=np.uint8)
    recall, oracle = [], []
    with np.load(output / 'candidates_cache.npz', allow_pickle=False) as cache:
        assert {key: cache[key].dtype for key in cache.files} == dtypes
        np.testing.assert_array_equal(cache['user_ids'], data.user_ids)
        np.testing.assert_array_equal(cache['offsets'], [0, 230, 460, 690])
        assert all(cache[key].shape == (690,) for key in dtypes.keys() - {'user_ids', 'offsets'})
        for batch in batches:
            for row, entry in enumerate(rank_inputs(batch, data)):
                index = batch.start + row
                segment = slice(*cache['offsets'][index:index + 2])
                items = cache['item_ids'][segment]
                expected = ranker.rank(*entry)['full_sid']
                np.testing.assert_array_equal(items[:200], expected.items)
                assert len(np.unique(items)) == len(items)
                assert not np.isin(items, data.seen_items(batch.ids[row])).any()
                rows = np.searchsorted(dataset.sid.ids, items)
                np.testing.assert_array_equal(cache['is_seen_item'][segment], ranker.train_count[rows] > 0)
                np.testing.assert_array_equal(cache['popularity'][segment], ranker.target_count[rows])
                raw = ranker.vectors[rows].astype(np.float32) @ batch.queries[row]
                np.testing.assert_allclose(cache['dcn_scores'][segment], raw, atol=5e-4, rtol=0)
                keys, logp = batch.levels[3]
                scores = dict(zip(keys[row], logp[row]))
                item_keys = dataset.sid.bucket_keys[dataset.sid.item_bucket[rows]]
                expected_beam = np.array([scores[key] for key in item_keys], dtype=np.float16)
                np.testing.assert_array_equal(cache['beam_logp'][segment], expected_beam)

                start, end = data.targets['offsets'][index:index + 2]
                keep = data.targets['main_positive'][start:end] & (data.targets['place'][start:end] <= 1)
                labels = data.targets['item_id'][start:end][keep]
                if len(labels):
                    denominator = min(200, len(labels))
                    recall.append(int(np.isin(labels, expected.items).sum()) / denominator)
                    oracle.append(min(200, int(np.isin(labels, items).sum())) / denominator)
    assert summary['splits']['all']['full_sid_recall@200'] == float(np.mean(recall))
    assert summary['splits']['all']['oracle@200'] == float(np.mean(oracle))


def test_oracle_caps_each_query_and_separates_pruning_from_ranking():
    counts = SliceTotals()
    hits = np.arange(205)
    counts.add(np.zeros(205, dtype=np.uint8), hits < 203, hits < 195)
    counts.add(np.array([1, 2, 3, 0], dtype=np.uint8), hits[:4] == 3, hits[:4] == 8)
    result = counts.summary()
    assert result['first_prune_depth'] == {'1': 1, '2': 1, '3': 1, 'survived': 206}
    assert result['beam_survival'] == {'level_1': 208 / 209, 'level_2': 207 / 209,
                                       'level_3': 206 / 209}
    assert result['in_bucket']['in_candidates_fraction'] == 204 / 206
    assert result['in_bucket']['in_top_200_fraction'] == 195 / 206
    assert result['oracle@200'] == (1 + 1 / 4) / 2
    assert result['full_sid_recall@200'] == (195 / 200) / 2
    assert result['oracle@200'] > result['full_sid_recall@200']


def test_uint8_main_positive_mask_indexes_as_boolean():
    main_positive = np.array([1], dtype=np.uint8)
    place = np.array([0], dtype=np.uint8)
    mask = (main_positive != 0) & ((place == 0) | (place == 1))
    assert mask.dtype == np.bool_
    assert np.array([42], dtype=np.int32)[mask].tolist() == [42]
