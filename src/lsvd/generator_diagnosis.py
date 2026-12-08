"""Diagnose a frozen generator on week25 and cache history-filtered candidates.

Cache columns are flat and in full_sid rank order. For query i, use
offsets[i]:offsets[i + 1]. Popularity is the raw training target count, and
is_seen_item marks items with any local training exposure.
"""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import nullcontext
from dataclasses import dataclass, field
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from threadpoolctl import threadpool_limits
import torch

from .generator_data import GeneratorData, ItemVectors, SIDBundle
from .generator_decode import DecodeConfig, PrefixTrie
from .generator_eval import PROXY_GROUPS, decode_batches, first_prune_depth, prepare_ranker, rank_inputs
from .generator_model import GeneratorConfig, GeneratorModel, LazyGeneratorConfig
from .generator_training import external_query, fixed_hash_users, make_ranker
from .two_tower_checkpoint import load_generator_checkpoint
from .two_tower_data import subset_evaluation
from .two_tower_retrieval import top_order
from .two_tower_runtime import configure_threads


K = 200
POPULARITY_BANDS = {'head': 3, 'mid': 2, 'tail': 1, 'unseen': 0}
CACHE_DTYPES = dict(item_ids=np.int32, beam_logp=np.float16, dcn_scores=np.float16,
                    popularity=np.int32, is_seen_item=np.uint8)


@dataclass
class SliceTotals:
    users: int = 0
    prune: np.ndarray = field(default_factory=lambda: np.zeros(4, dtype=np.int64))
    pool_hits: int = 0
    top_hits: int = 0
    beam_oracle: float = 0.
    oracle: float = 0.
    recall: float = 0.

    def add(self, depth, in_pool, in_top):
        denominator = min(K, len(depth))
        if denominator:
            counts = np.bincount(depth, minlength=4)
            pool_hits = int(in_pool.sum())
            top_hits = int(in_top.sum())
            self.users += 1
            self.prune += counts
            self.pool_hits += pool_hits
            self.top_hits += top_hits
            self.beam_oracle += min(K, int(counts[0])) / denominator
            self.oracle += min(K, pool_hits) / denominator
            self.recall += top_hits / denominator

    def summary(self):
        survived, first, second, third = map(int, self.prune)
        targets = survived + first + second + third
        return {
            'n_users': self.users,
            'n_targets': targets,
            'beam_survival': {
                'level_1': (survived + second + third) / targets if targets else None,
                'level_2': (survived + third) / targets if targets else None,
                'level_3': survived / targets if targets else None,
            },
            'first_prune_depth': {'1': first, '2': second, '3': third, 'survived': survived},
            'beam_oracle@200': self.beam_oracle / self.users if self.users else None,
            'oracle@200': self.oracle / self.users if self.users else None,
            'full_sid_recall@200': self.recall / self.users if self.users else None,
            'in_bucket': {
                'candidate_hits': self.pool_hits,
                'top_200_hits': self.top_hits,
                'in_candidates_fraction': self.pool_hits / survived if survived else None,
                'in_top_200_fraction': self.top_hits / survived if survived else None,
            },
        }


def rank_candidates(ranker, job):
    entry, dcn_query = job
    if entry is None:
        return None
    keys, logp, _, _, query, seen = entry
    rows, scores, _ = ranker._expand_full(keys, logp, query, np.unique(seen))
    rows, _ = top_order(rows, scores, ranker, ranker.ties, ranker.config.candidate_budget)
    item_keys = ranker.bundle.bucket_keys[ranker.bundle.item_bucket[rows]].astype(keys.dtype)
    order = np.argsort(keys)
    beam_logp = logp[order[np.searchsorted(keys, item_keys, sorter=order)]]
    dcn_scores = ranker.vectors[rows].astype(np.float32) @ dcn_query
    return dict(item_ids=ranker.ids[rows], beam_logp=beam_logp, dcn_scores=dcn_scores,
                popularity=ranker.target_count[rows], is_seen_item=ranker.train_count[rows] > 0)


def diagnose(model, dataset, data, decode, device, precision, scorer, output, *, query_batch_size):
    sid = dataset.sid
    trie = PrefixTrie(sid.prefixes, sid.size, device)
    ranker = make_ranker(dataset, decode)
    prepare_ranker(ranker, ('full_sid',))
    workers = min(decode.ranking_workers, torch.get_num_threads())
    batches = decode_batches(model, dataset, data, decode, device, precision,
                             query_batch_size=query_batch_size, external_query=scorer, trie=trie)
    totals = {name: SliceTotals() for name in ('all', *PROXY_GROUPS, *POPULARITY_BANDS)}
    targets = data.targets
    offsets = np.zeros(len(data.user_ids) + 1, dtype=np.int32)
    empty = np.empty(0, dtype=np.int32)
    usable_queries = 0
    blas = threadpool_limits(limits=1, user_api='blas') if workers > 1 else nullcontext()

    # Flat candidate columns use CSR offsets. Disk-backed staging bounds RAM on full week25.
    with TemporaryDirectory(dir=output) as scratch, ThreadPoolExecutor(workers) as pool, blas:
        columns = {name: np.lib.format.open_memmap(
            Path(scratch) / f'{name}.npy', mode='w+', dtype=dtype,
            shape=(len(data.user_ids) * decode.candidate_budget,),
        ) for name, dtype in CACHE_DTYPES.items()}
        for batch in batches:
            dcn_queries = (scorer(batch.ids).float().cpu().numpy() if model.config.shared_head
                           else batch.queries)
            jobs = zip(rank_inputs(batch, data), dcn_queries)
            ranked = pool.map(partial(rank_candidates, ranker), jobs)
            usable_queries += int(batch.usable.sum())
            for row, candidates in enumerate(ranked):
                index = batch.start + row
                start = int(offsets[index])
                item_ids = empty if candidates is None else candidates['item_ids']
                stop = start + len(item_ids)
                offsets[index + 1] = stop
                if candidates is not None:
                    for name, values in candidates.items():
                        columns[name][start:stop] = values

                target_slice = slice(*targets['offsets'][index:index + 2])
                place = targets['place'][target_slice]
                main = (targets['main_positive'][target_slice] != 0) & ((place == 0) | (place == 1))
                labels = targets['item_id'][target_slice][main]
                target_rows = np.searchsorted(sid.ids, labels)
                keys = sid.bucket_keys[sid.item_bucket[target_rows]]
                levels = {depth: ids[row] if batch.usable[row] else empty
                          for depth, (ids, _) in batch.levels.items()}
                depth = first_prune_depth(keys, levels, sid.size)
                groups = dataset.catalog.groups[target_rows]
                popularity = targets['popularity_tier'][target_slice][main]
                in_pool = np.isin(labels, item_ids)
                in_top = np.isin(labels, item_ids[:K])
                totals['all'].add(depth, in_pool, in_top)
                for name, group in PROXY_GROUPS.items():
                    mask = groups == group
                    totals[name].add(depth[mask], in_pool[mask], in_top[mask])
                for name, band in POPULARITY_BANDS.items():
                    mask = popularity == band
                    totals[name].add(depth[mask], in_pool[mask], in_top[mask])

        with (output / 'candidates_cache.npz').open('xb') as cache:
            np.savez_compressed(cache, user_ids=data.user_ids.astype(np.int32), offsets=offsets,
                                **{name: values[:offsets[-1]] for name, values in columns.items()})
    return dict(usable_queries=usable_queries,
                splits={name: total.summary() for name, total in totals.items()})


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--sid', type=Path, required=True)
    parser.add_argument('--sid-sha256', required=True)
    parser.add_argument('--item-vectors', type=Path, required=True)
    parser.add_argument('--item-vectors-sha256', required=True)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--external-checkpoint', type=Path, required=True,
                        help='frozen DCN scoring checkpoint used for cached scores')
    parser.add_argument('--external-checkpoint-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--precision', choices=('fp32', 'bf16'), default='fp32')
    parser.add_argument('--beam-widths', type=int, nargs=3, default=(1024, 1024, 1024))
    parser.add_argument('--candidate-budget', type=int, default=2000)
    parser.add_argument('--ranking-workers', type=int, default=16)
    parser.add_argument('--query-batch-size', type=int, default=16)
    parser.add_argument('--sample-users', type=int, default=0, help='fixed hash sample size (0 = all)')
    parser.add_argument('--threads', type=int, default=16)
    args = parser.parse_args(argv)
    if args.query_batch_size < 1 or args.sample_users < 0:
        parser.error('query batch size must be positive and sample users must be nonnegative')

    configure_threads(args.threads)
    saved = load_generator_checkpoint(args.checkpoint, mmap=True)
    config_fields = dict(saved['config'])
    architecture = config_fields.pop('architecture', GeneratorConfig.architecture)
    config_type = LazyGeneratorConfig if architecture == 'lazy_decoder' else GeneratorConfig
    config = config_type(**config_fields)
    input_norm = saved.get('training_state', {}).get('input_norm', False)
    model = GeneratorModel(config, input_norm=input_norm)
    model.load_state_dict(saved['model'])
    del saved
    model.to(args.device).eval()

    sid = SIDBundle(args.sid, expected_sha256=args.sid_sha256)
    vectors = ItemVectors(args.item_vectors, expected_sha256=args.item_vectors_sha256)
    dataset = GeneratorData(args.dataset, sid, vectors, args.device, max_history=config.max_history)
    scorer = external_query(args.dataset, args.external_checkpoint, args.device,
                            checkpoint_sha256=args.external_checkpoint_sha256, vectors=vectors)
    data = dataset.evaluation
    if args.sample_users and len(data.user_ids):
        data = subset_evaluation(data, fixed_hash_users(data, limit=args.sample_users))
    # A narrow SID beam can still expand to more than K items through collisions.
    decode = DecodeConfig(beam_widths=args.beam_widths, candidate_budget=args.candidate_budget,
                          k=min(K, args.candidate_budget, args.beam_widths[-1]),
                          ranking_workers=args.ranking_workers)

    args.output.mkdir(parents=True, exist_ok=True)
    result = diagnose(model, dataset, data, decode, args.device, args.precision, scorer,
                      args.output, query_batch_size=args.query_batch_size)
    result.update(validation_week=25, queries=len(data.user_ids), sample_users=args.sample_users,
                  device=args.device, precision=args.precision, beam_widths=decode.beam_widths,
                  candidate_budget=decode.candidate_budget, history_mode=config.history_mode,
                  input_norm=input_norm)
    with (args.output / 'diagnosis_summary.json').open('x') as summary:
        summary.write(json.dumps(result, indent=2) + '\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
