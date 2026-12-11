"""Recompute two-tower activity groups, ANN/exact overlap and hits from a saved best.pt."""

import argparse
import json
from pathlib import Path

import torch

from .two_tower import TowerConfig, TwoTower
from .two_tower_prepare import load_tensor_dataset, sha256_file
from .two_tower_retrieval import (activity_group_indices, evaluate_activity_path, retrieve,
                                  save_per_query_hits)
from .two_tower_run import STRUCTURES
from .two_tower_runtime import configure_threads


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True, help="run root or published results directory")
    parser.add_argument("--dataset", type=Path, help="original evaluation tensor dataset, defaults to RUN/tensors")
    parser.add_argument("--output", type=Path, required=True, help="new JSON file")
    parser.add_argument("--device", choices=("cpu", "cuda", "mps"), default="cpu")
    parser.add_argument("--threads", type=int)
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--ann-exact-users", type=int)
    args = parser.parse_args(argv)
    if args.ann_exact_users is not None and args.ann_exact_users < 1:
        parser.error("--ann-exact-users must be positive")

    results = args.run / "results" if (args.run / "results").is_dir() else args.run
    saved = torch.load(results / "best.pt", map_location="cpu", weights_only=True, mmap=True)
    dataset = args.dataset or args.run / "tensors"
    if saved.get("training_state", {}).get("data_identity") != sha256_file(dataset / "manifest.json"):
        raise ValueError("checkpoint dataset identity differs")
    config = TowerConfig(**saved["config"])
    audit_users = args.ann_exact_users or config.ann_exact_users or TowerConfig.ann_exact_users
    configure_threads(args.threads)
    _, catalog, store, data = load_tensor_dataset(dataset, config)
    model = TwoTower(catalog, config, STRUCTURES[saved["structure"]][0]).to(args.device)
    model.load_state_dict(saved["model"])
    del saved

    indices = activity_group_indices(store, data)
    report = {"ann_exact_overlap": {}}
    hits = {}
    for cold, key, path in ((False, "activity_groups", "main"),
                            (True, "cold_activity_groups", "cold")):
        predictions, retrieval = retrieve(model, catalog, store, data, args.device,
                                          cold=cold, exact_users=0, ann_exact_users=audit_users)
        report[key], hits[path] = evaluate_activity_path(catalog, data, predictions, indices, args.replicates)
        report["ann_exact_overlap"][path] = retrieval["ann_exact_overlap"]
        del predictions
    save_per_query_hits(args.output.with_name("per_query_hits.npz"), data.user_ids,
                        hits["main"], hits["cold"])
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
