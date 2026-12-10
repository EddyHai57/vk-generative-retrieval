"""Generator training and week25 evaluation on the frozen tensor inputs."""

import argparse
from contextlib import ExitStack, contextmanager, nullcontext
import copy
from dataclasses import asdict, replace
import hashlib
import json
import math
from pathlib import Path
import random
import time

import numpy as np
import torch
from vkgr import tiger_arch

from .generator_decode import DecodeConfig, GeneratorRanker, PrefixTrie
from .generator_eval import ROUTES, early_recall, evaluate_predictions, predict, report_ks, supply_summary
from .generator_model import GeneratorConfig, GeneratorModel, LazyGeneratorConfig
from .pre_rental_deploy import sha256_file, verify_manifest
from .pre_rental_probe import write_receipt
from .two_tower import user_hash
from .two_tower_checkpoint import CheckpointManager, load_generator_checkpoint
from .two_tower_data import encode_batch, subset_evaluation
from .two_tower_runtime import configure_threads, precision_mode
from .two_tower_tensors import disk_shuffle


GENERATOR_RECIPE = dict(grad_clip_norm=1.0, warmup_steps=2000,
                        schedule='cosine', min_lr_ratio=0.1)


def recipe_lr_multiplier(step, total_steps, recipe):
    warmup = recipe['warmup_steps']
    if step <= warmup or total_steps <= warmup:
        return min(step, warmup) / warmup
    fraction = (min(step, total_steps) - warmup) / (total_steps - warmup)
    floor = recipe['min_lr_ratio']
    return floor + (1 - floor) * (1 + math.cos(math.pi * fraction)) / 2


class GeneratorSession:
    def __init__(self, dataset, config, device, output, *, identity, precision='fp32',
                 positions=None, resume=None, recipe=None, input_norm=False):
        self.dataset, self.config, self.device = dataset, config, device
        self.output = Path(output)
        self.output.mkdir(parents=True, exist_ok=False)
        self.precision, self.identity = precision, identity
        self.positions = dataset.main_positions if positions is None else positions
        self.epoch_targets = len(self.positions)
        if not self.epoch_targets:
            raise ValueError('no main-ruler training targets')
        random.seed(config.seed)
        np.random.seed(config.seed % (2**32))
        torch.manual_seed(config.seed)
        self.input_norm = input_norm
        self.model = GeneratorModel(config, input_norm=input_norm).to(device)
        self.optimizer = torch.optim.AdamW(self.model.parameters(), lr=config.learning_rate)
        self.recipe = recipe
        self.scheduler = None
        if recipe is not None:
            steps_per_epoch = math.ceil(self.epoch_targets / config.batch_size)
            total_steps = config.epochs * steps_per_epoch
            # LambdaLR starts at index zero. The first optimizer update is step one.
            self.scheduler = torch.optim.lr_scheduler.LambdaLR(
                self.optimizer, lambda completed: recipe_lr_multiplier(completed + 1, total_steps, recipe))
        self.manager = CheckpointManager(self.output / 'checkpoints')
        self.rng = np.random.default_rng(config.seed)
        self.order = self.shuffle_before = None
        self.epoch = self.cursor = self.global_step = 0
        self.records = []
        self.progress = dict(best=-float('inf'), bad=0, epochs=[], validation_sid_loss=[])
        self.best_payload = None
        if resume is not None:
            def validate_input_norm(saved):
                if saved['training_state'].get('input_norm', False) != input_norm:
                    raise ValueError('generator checkpoint input_norm differs')

            saved = self.manager.restore(resume, self.model, self.optimizer,
                                         scheduler=self.scheduler, generator=True,
                                         validate_state=validate_input_norm)
            state = saved['training_state']
            if state.get('recipe') != self.recipe:
                raise ValueError('generator checkpoint training recipe differs')
            if (state['identity'] != identity or saved['config'] != asdict(config)
                    or state['precision'] != precision or state['epoch_targets'] != self.epoch_targets):
                raise ValueError('generator checkpoint configuration or input identity differs')
            self.epoch, self.global_step = saved['epoch'] - 1, saved['step']
            self.cursor = saved['shuffle']['cursor']
            self.shuffle_before = saved['shuffle']['before']
            self.rng.bit_generator.state = saved['shuffle']['after']
            self.records, self.progress = state['records'], state['progress']
            for epoch in self.progress['epochs']:
                for route in epoch['supply'].values():
                    for values in route.values():
                        for key in ('p10', 'p50', 'p90'):
                            values[key] = float(values[key])
            self.best_payload = state['best_payload']
            if self.best_payload is None and saved['is_best']:
                self.best_payload = torch.from_numpy(np.memmap(resume, dtype=np.uint8, mode='c'))
            if self.best_payload is not None:
                self.manager.import_best(self.best_payload)

    def _ensure_order(self):
        if self.cursor == self.epoch_targets:
            self.epoch += 1
            self.cursor = 0
            self.order = self.shuffle_before = None
        if self.order is None:
            if self.shuffle_before is None:
                self.shuffle_before = copy.deepcopy(self.rng.bit_generator.state)
            else:
                self.rng.bit_generator.state = self.shuffle_before
            self.order = disk_shuffle(self.output / f'epoch-{self.epoch + 1}-order.npy',
                                      self.epoch_targets, self.rng)

    def step(self):
        started = time.perf_counter()
        self._ensure_order()
        selected = self.order[self.cursor:self.cursor + self.config.batch_size]
        batch = self.dataset.training_batch(self.positions[selected])
        prepared = time.perf_counter()
        self.model.train()
        self.optimizer.zero_grad(set_to_none=True)
        with precision_mode(self.device, self.precision):
            total, sid, dense = self.model.loss(*batch)
        loss, sid_loss, dense_loss = map(float, (total.detach(), sid.detach(), dense.detach()))
        if not np.isfinite([loss, sid_loss, dense_loss]).all():
            raise ValueError('nonfinite generator loss')
        total.backward()
        if self.recipe is None:
            grad_norm = torch.nn.utils.get_total_norm(
                [parameter.grad for parameter in self.model.parameters() if parameter.grad is not None])
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.recipe['grad_clip_norm'],
                                                       error_if_nonfinite=True)
        lr = self.optimizer.param_groups[0]['lr']
        self.optimizer.step()
        if self.scheduler is not None:
            self.scheduler.step()
        self.cursor += len(selected)
        self.global_step += 1
        grad_norm = float(grad_norm)
        row = dict(epoch=self.epoch + 1, step=self.global_step, loss=loss,
                   sid_loss=sid_loss, dense_loss=dense_loss, targets=len(selected),
                   assembly_seconds=prepared - started, seconds=time.perf_counter() - started,
                   epoch_finished=self.cursor == self.epoch_targets, grad_norm=grad_norm, lr=lr)
        self.records.append(row)
        return row

    def save(self, *, is_best=False):
        if self.shuffle_before is None:
            self._ensure_order()
        state = dict(identity=self.identity, precision=self.precision, epoch_targets=self.epoch_targets,
                     records=self.records, progress=self.progress,
                     best_payload=None if is_best else self.best_payload)
        if self.recipe is not None:
            state['recipe'] = self.recipe
        if self.input_norm:
            state['input_norm'] = True
        saved = self.manager.save(self.model, self.optimizer, epoch=self.epoch + 1,
                                  step=self.global_step, config=self.config, structure='generator',
                                  is_best=is_best, training_state=state, scheduler=self.scheduler,
                                  shuffle=dict(before=self.shuffle_before,
                                               after=self.rng.bit_generator.state, cursor=self.cursor))
        if is_best:
            self.best_payload = torch.from_numpy(np.memmap(saved, dtype=np.uint8, mode='c'))
        return saved


def external_query(dataset_path, checkpoint, device, *, checkpoint_sha256=None,
                   vectors=None, **binding):
    from .generator_data import load_external_tower

    if checkpoint is None or (checkpoint_sha256 is not None and
                              sha256_file(checkpoint) != checkpoint_sha256):
        raise ValueError('external two-tower checkpoint SHA256 differs or is missing')
    if (vectors is not None and
            vectors.manifest['checkpoint']['checkpoint_sha256'] != checkpoint_sha256):
        raise ValueError('external query and frozen vectors must share the best checkpoint')
    model, catalog, store = load_external_tower(dataset_path, checkpoint, device, **binding)
    model.eval()

    def encode(user_ids):
        batch = store.query_batch(user_ids, model.config, device)
        with torch.no_grad(), precision_mode(device, 'fp32'):
            return encode_batch(model, catalog, batch, device)
    return encode


def fixed_hash_users(data, *, limit=0):
    return np.sort(np.asarray(sorted(data.user_ids, key=user_hash)[:limit]
                              if limit else data.user_ids))


def positions_for_users(dataset, users):
    store = dataset.store
    users = np.asarray(users)
    user_rows = np.searchsorted(store.user_ids, users)
    if not len(store.user_ids):
        return dataset.main_positions[:0]
    bounded = np.minimum(user_rows, len(store.user_ids) - 1)
    user_rows = user_rows[(user_rows < len(store.user_ids)) & (store.user_ids[bounded] == users)]
    boundaries = np.searchsorted(dataset.main_positions,
                                 np.stack((store.offsets[user_rows], store.offsets[user_rows + 1]), 1))
    return np.concatenate([dataset.main_positions[a:b] for a, b in boundaries]) if len(boundaries) else dataset.main_positions[:0]


def make_ranker(dataset, settings, *, ties=None):
    return GeneratorRanker(dataset.sid, dataset.vectors.full, dataset.catalog.columns['train_count'],
                           dataset.arrays['catalog_target_count'], settings, ties=ties)


def config_from_plan(run, sid, vectors):
    config_type = LazyGeneratorConfig if run.get('architecture') == 'lazy_decoder' else GeneratorConfig
    optional = ('batch_size', 'd_model', 'heads', 'head_dim', 'encoder_layers',
                'decoder_layers', 'ff', 'learning_rate')
    return config_type(size=sid.size, vector_dim=vectors.full.shape[1],
                       history_mode=run['history_mode'], shared_head=run['shared_head'],
                       seed=run['seed'], epochs=run['epochs'], patience=run['patience'],
                       **{name: run[name] for name in optional if name in run})


def validation_examples(data, limit=256):
    examples = []
    offsets = data.targets['offsets']
    for row in sorted(range(len(data.user_ids)), key=lambda i: user_hash(data.user_ids[i])):
        a, b = offsets[row:row + 2]
        keep = (data.targets['main_positive'][a:b] != 0) & (data.targets['place'][a:b] <= 1)
        matches = data.targets['item_id'][a:b][keep]
        if len(matches):
            examples.append((data.user_ids[row], matches[0]))
            if len(examples) == limit:
                break
    return examples


@contextmanager
def first_layer_logits(model, logits):
    sides = ('encoder', 'decoder')
    logits.update({side + '0_max_logit': None for side in sides})
    if model.transformer is None:
        yield
        return
    active = None
    original = tiger_arch.sdpa

    def start(key):
        def before(_module, _args):
            nonlocal active
            active = key
        return before

    def after(_module, _args, _result):
        nonlocal active
        active = None

    def measure(q, k, v, mask, dropout, is_causal):
        if active is not None:
            with torch.no_grad(), torch.autocast(device_type=q.device.type, enabled=False):
                scores = (q.double() @ k.double().transpose(-2, -1)).abs()
                if mask is not None:
                    blocked = ~mask if mask.dtype == torch.bool else mask.isneginf()
                    scores.masked_fill_(blocked, 0)
                if is_causal:
                    blocked = torch.ones(scores.shape[-2:], device=scores.device, dtype=torch.bool).triu(1)
                    scores.masked_fill_(blocked, 0)
                peak = float(scores.amax()) / math.sqrt(q.shape[-1])
                previous = logits[active]
                logits[active] = peak if previous is None else max(peak, previous)
        return original(q, k, v, mask, dropout, is_causal)

    with ExitStack() as cleanup:
        for side in sides:
            layers = getattr(model.transformer, side).layers
            if layers:
                module = layers[0].self_attn
                before = module.register_forward_pre_hook(start(side + '0_max_logit'))
                following = module.register_forward_hook(after)
                cleanup.callback(before.remove)
                cleanup.callback(following.remove)
        tiger_arch.sdpa = measure
        cleanup.callback(setattr, tiger_arch, 'sdpa', original)
        yield


def validation_loss(session, examples, batch_size, *, logits=None):
    model, dataset, device = session.model, session.dataset, session.device
    model.eval()
    total = 0.
    trace = first_layer_logits(model, logits) if logits is not None else nullcontext()
    with trace, torch.no_grad(), precision_mode(device, session.precision):
        for start in range(0, len(examples), batch_size):
            events = examples[start:start + batch_size]
            users, items = map(np.asarray, zip(*events))
            history = dataset.query_batch(users)
            rows = np.searchsorted(dataset.sid.ids, items)
            codes = torch.as_tensor(dataset.sid.codes[rows].astype(np.int64), device=device)
            total += float(model.sid_loss(history, codes)) * len(events)
    return total / len(examples) if examples else None


def training_finished(progress, *, epochs, patience):
    return len(progress['epochs']) >= epochs or progress['bad'] >= patience


def model_tensor_sha256(state):
    digest = hashlib.sha256()
    for name, tensor in sorted(state.items()):
        digest.update(json.dumps((name, str(tensor.dtype), list(tensor.shape))).encode())
        digest.update(tensor.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy())
    return digest.hexdigest()


def fit_generator(dataset, config, device, output, *, identity, precision='fp32',
                  positions=None, eval_data=None, decode=None, resume=None,
                  checkpoint_every=1000, sid_eval_every=1000, external_scorer=None,
                  control=None, max_steps=0, query_batch_size=8, replicates=1000,
                  early_beam_widths=(256, 256, 256), final_only=False, check_boundary=None, recipe=None,
                  input_norm=False):
    output = Path(output)
    if final_only and resume is None:
        raise ValueError('final evaluation requires a completed training checkpoint')
    decode = decode or DecodeConfig()
    if decode.k == 1000 and decode.beam_widths[-1] < 1024:
        raise ValueError('formal K=1000 requires final beam width >=1024')
    if eval_data is None:
        eval_data = dataset.evaluation
    early_users = np.asarray([u for u in eval_data.user_ids
                              if user_hash(u, config.user_hash_seed) % 10 == 0])
    if not len(early_users):
        raise ValueError('fixed early-stop hash cohort is empty')
    early = subset_evaluation(eval_data, early_users)
    examples = validation_examples(early)
    early_decode = replace(decode, k=200, beam_widths=early_beam_widths,
                           candidate_budget=max(200, decode.candidate_budget),
                           ranking='item', popularity_weight=.02,
                           new_item_quota=None if decode.new_item_quota is None
                           else min(200, decode.new_item_quota))
    if early_decode.beam_widths[-1] < 256:
        raise ValueError('early-stop K=200 requires final beam width >=256')
    early_ranker = make_ranker(dataset, early_decode)
    trie = PrefixTrie(dataset.sid.prefixes, dataset.sid.size, device)
    session = GeneratorSession(dataset, config, device, output, identity=identity,
                               precision=precision, positions=positions, resume=resume, recipe=recipe,
                               input_norm=input_norm)
    stop_limits = dict(epochs=config.epochs, patience=config.patience)
    if final_only and not training_finished(session.progress, **stop_limits):
        raise ValueError('generator checkpoint training has not ended')

    def check(phase):
        return control is not None and control(session, phase)

    def pause(saved=None):
        path = saved if saved is not None else session.save()
        return dict(status='paused', steps=session.global_step, checkpoint=path.name)

    def record_sid_validation():
        records = session.progress['validation_sid_loss']
        if not records or records[-1]['step'] != session.global_step:
            logits = {}
            loss = validation_loss(session, examples, query_batch_size, logits=logits)
            records.append(dict(step=session.global_step, targets=len(examples), loss=loss, **logits))

    def finish_epoch():
        record_sid_validation()
        supply = {}
        score = early_recall(session.model, dataset, early, early_ranker, early_decode,
                             device, precision, external_query=external_scorer, trie=trie,
                             query_batch_size=query_batch_size, supply=supply)
        improved = score is not None and score > session.progress['best']
        if improved:
            session.progress.update(best=score, bad=0)
        else:
            session.progress['bad'] += 1
        session.progress['epochs'].append(dict(epoch=session.epoch + 1, recall_at_200=score,
                                                beam_widths=early_decode.beam_widths, supply=supply))
        return session.save(is_best=improved)

    latest = None
    if not final_only:
        if check('training'):
            return pause()
        if (session.cursor == session.epoch_targets
                and len(session.progress['epochs']) <= session.epoch):
            saved = finish_epoch()
            if check('training'):
                return pause(saved)
        while not training_finished(session.progress, **stop_limits):
            if max_steps and session.global_step >= max_steps:
                break
            row = session.step()
            if check('training'):
                return pause()
            if row['epoch_finished']:
                if check('epoch_evaluation'):
                    return pause()
                saved = finish_epoch()
                if check('training'):
                    return pause(saved)
            else:
                if sid_eval_every and session.global_step % sid_eval_every == 0:
                    record_sid_validation()
                if checkpoint_every and session.global_step % checkpoint_every == 0:
                    session.save()
        latest = session.save()
    if check('final_evaluation'):
        if final_only:
            return dict(status='paused', steps=session.global_step)
        return pause(latest)
    final_started = time.perf_counter()
    if not final_only:
        record_sid_validation()
    best = session.manager.best
    if best is None and (final_only or not max_steps):
        raise ValueError('no epoch produced a valid early-stop score')
    checkpoint = best or latest
    weights = load_generator_checkpoint(checkpoint, mmap=True)
    session.model.load_state_dict(weights['model'])
    del weights
    recovery = {}
    if final_only:
        recovery = dict(new_training_steps=0, imported_best_sha256=sha256_file(checkpoint),
                        evaluated_model_sha256=model_tensor_sha256(session.model.state_dict()))
    if check_boundary is not None:
        check_boundary()
    ranker = make_ranker(dataset, decode, ties=early_ranker.ties)
    routes = ('full_sid',) if decode.ranking == 'beam_product' else ROUTES
    rankings, counts = predict(session.model, dataset, eval_data, ranker, decode, device, precision,
                               external_query=external_scorer, trie=trie,
                               query_batch_size=query_batch_size, routes=routes,
                               trace_batch=None if check_boundary is None else lambda _: check_boundary())
    evaluate_predictions(eval_data, rankings, dataset.catalog.groups, replicates=replicates, k=decode.k,
                         output=output / 'evaluation', check_boundary=check_boundary)
    result = dict(status='complete', best_checkpoint=str(checkpoint.relative_to(output)),
                  checkpoint_source='early_stop_best' if best else 'latest_smoke_step',
                  steps=session.global_step, epochs=session.progress['epochs'],
                  validation_sid_loss=session.progress['validation_sid_loss'],
                  decode=asdict(decode), candidates=counts, queries=len(eval_data.user_ids),
                  supply=supply_summary(rankings, report_ks(decode.k)),
                  config=asdict(config), precision=precision, identity=identity, **recovery)
    if recipe is not None:
        result.update(recipe=recipe, final_evaluation_seconds=time.perf_counter() - final_started)
    if input_norm:
        result['input_norm'] = True
    write_receipt(output / 'generator_summary.json', result)
    return result


def main(argv=None):
    from .generator_data import GeneratorData, ItemVectors, SIDBundle

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset', type=Path, required=True)
    parser.add_argument('--sid', type=Path, required=True)
    parser.add_argument('--sid-sha256', required=True)
    parser.add_argument('--item-vectors', type=Path, required=True)
    parser.add_argument('--item-vectors-sha256', required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--threads', type=int)
    parser.add_argument('--precision', choices=('fp32', 'tf32', 'bf16'), default='fp32')
    parser.add_argument('--history-mode', choices=('event', 'tiger', 'event_no_feedback'), default='event')
    parser.add_argument('--two-tower-checkpoint', type=Path)
    parser.add_argument('--two-tower-sha256')
    parser.add_argument('--resume', type=Path)
    parser.add_argument('--batch-size', type=int, default=1024)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--max-steps', type=int, default=0)
    parser.add_argument('--smoke-users', type=int, default=0)
    parser.add_argument('--beam-widths', type=int, nargs=3, default=(1024, 1024, 1024))
    parser.add_argument('--early-beam-widths', type=int, nargs=3, default=(256, 256, 256))
    parser.add_argument('--prefix-beam-width', type=int, default=64)
    parser.add_argument('--ranking-workers', type=int, default=4)
    parser.add_argument('--prefix-limit', type=int, default=256)
    parser.add_argument('--candidate-budget', type=int, default=2000)
    parser.add_argument('--k', type=int, default=1000)
    parser.add_argument('--new-item-quota', type=int)
    parser.add_argument('--ranking', choices=('item', 'beam_product'), default='item')
    parser.add_argument('--popularity-weight', type=float, default=.02)
    parser.add_argument('--ann-nlist', type=int, default=4096)
    parser.add_argument('--ann-nprobe', type=int, default=64)
    parser.add_argument('--query-batch-size', type=int, default=8)
    parser.add_argument('--replicates', type=int, default=1000)
    args = parser.parse_args(argv)
    if bool(args.two_tower_checkpoint) != bool(args.two_tower_sha256):
        parser.error('external scoring requires checkpoint and SHA256')
    configure_threads(args.threads)
    manifest = args.dataset / 'manifest.json'
    verify_manifest(args.dataset, manifest)
    sid = SIDBundle(args.sid, expected_sha256=args.sid_sha256)
    vectors = ItemVectors(args.item_vectors, expected_sha256=args.item_vectors_sha256)
    dataset = GeneratorData(args.dataset, sid, vectors, device=args.device)
    config = GeneratorConfig(size=sid.size, vector_dim=vectors.full.shape[1],
                             shared_head=args.two_tower_checkpoint is None,
                             history_mode=args.history_mode, batch_size=args.batch_size,
                             seed=args.seed, epochs=args.epochs)
    settings = DecodeConfig(beam_widths=args.beam_widths, prefix_beam_width=args.prefix_beam_width,
                            prefix_limit=args.prefix_limit, ranking_workers=args.ranking_workers,
                            candidate_budget=args.candidate_budget, k=args.k,
                            new_item_quota=args.new_item_quota, ranking=args.ranking,
                            popularity_weight=args.popularity_weight,
                            ann_nlist=args.ann_nlist, ann_nprobe=args.ann_nprobe)
    scorer = (external_query(args.dataset, args.two_tower_checkpoint, args.device,
                             checkpoint_sha256=args.two_tower_sha256, vectors=vectors)
              if args.two_tower_checkpoint else None)
    users = fixed_hash_users(dataset.evaluation, limit=args.smoke_users)
    subset = subset_evaluation(dataset.evaluation, users) if args.smoke_users else dataset.evaluation
    positions = positions_for_users(dataset, users) if args.smoke_users else None
    identity = dict(data_sha256=sha256_file(manifest),
                    sid_sha256=sid.sha256, item_vectors_sha256=vectors.sha256,
                    external_checkpoint_sha256=args.two_tower_sha256,
                    users_sha256=hashlib.sha256(users.tobytes()).hexdigest(),
                    decode=asdict(settings), early_beam_widths=list(args.early_beam_widths))
    result = fit_generator(dataset, config, args.device, args.output, identity=identity,
                           precision=args.precision, positions=positions, eval_data=subset,
                           decode=settings, resume=args.resume, max_steps=args.max_steps,
                           external_scorer=scorer, query_batch_size=args.query_batch_size,
                           replicates=args.replicates, early_beam_widths=args.early_beam_widths,
                           sid_eval_every=min(50, args.max_steps) if args.max_steps else 1000)
    print(json.dumps({key: result.get(key) for key in ('status', 'steps', 'queries',
                                                       'checkpoint_source')}), flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
