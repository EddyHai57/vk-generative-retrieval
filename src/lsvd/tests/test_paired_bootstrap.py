from dataclasses import replace
import json
import subprocess
import sys

import numpy as np

from lsvd.evaluation import evaluate
from lsvd.two_tower import TowerConfig
from lsvd.two_tower_data import synthetic
from lsvd.two_tower_retrieval import (activity_group_indices, evaluate_activity_path,
                                      save_per_query_hits)
from lsvd.two_tower_run import primary


def test_identical_per_query_hits_match_evaluation_after_user_alignment(tmp_path):
    catalog, store, data, _ = synthetic(TowerConfig(), user_count=4, item_count=900)
    targets = data.targets['item_id'].reshape(4, -1)
    catalog.groups[catalog.rows(targets[:, 0])] = 1
    main = {user: row[:user].tolist() for user, row in zip(data.user_ids, targets)}
    cold = {user: row[2:].tolist() for user, row in zip(data.user_ids, targets)}
    base = tmp_path / 'per_query_hits.npz'
    indices = activity_group_indices(store, data)
    _, main_hits = evaluate_activity_path(catalog, data, main, indices, replicates=8)
    _, cold_hits = evaluate_activity_path(catalog, data, cold, indices, replicates=8)
    save_per_query_hits(base, data.user_ids, main_hits, cold_hits)
    reordered = tmp_path / 'reordered.npz'
    with np.load(base) as archive:
        np.savez(reordered, **{key: archive[key][::-1] for key in archive.files})

    result = subprocess.run([sys.executable, '-m', 'lsvd.paired_bootstrap', '--base', str(base),
                             '--new', str(reordered), '--replicates', '8'],
                            check=True, capture_output=True, text=True)
    report = json.loads(result.stdout)
    global_new = catalog.groups[catalog.rows(data.targets['item_id'])] == 2
    grouped = replace(data, targets=dict(data.targets,
                      main_positive=data.targets['main_positive'] & global_new))
    for path, predictions in (('main', main), ('cold', cold)):
        for slice_name, sliced in (('main', data), ('global_new', grouped)):
            expected = primary(evaluate(sliced, predictions, model_name=path, ks=(200,),
                                        replicates=8))['macro_capped']
            row = report[path][slice_name]
            assert row['base_macro_capped'] == row['new_macro_capped'] == expected
            assert row['difference'] == 0
            assert row['ci95'] == [0, 0]
