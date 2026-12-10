import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
import torch


class GeneratorSessionTests(unittest.TestCase):
    def test_resume_replays_same_losses_and_model(self):
        self._assert_resume("encoder_decoder")

    def test_lazy_resume_replays_same_losses_and_model(self):
        self._assert_resume("lazy_decoder")

    def _assert_resume(self, architecture):
        from lsvd import generator_model
        from lsvd.generator_training import GeneratorSession
        from lsvd.two_tower_tensors import PositiveIndex

        class Fixture:
            main_positions = np.arange(12, dtype=np.int32)

            def training_batch(self, positions):
                count = len(positions)
                keys = torch.as_tensor(positions.copy()).long()
                codes = torch.stack((keys % 3, keys // 3, keys % 2), dim=1)
                history = dict(codes=codes[:, None, :], valid=torch.ones(count, 1).bool(),
                               cold=torch.ones(count, 1, 4), feedback=torch.zeros(count, 1, 9),
                               ratio=torch.zeros(count, 1), place=torch.ones(count, 1).long(),
                               gap=torch.ones(count, 1).long(), position=torch.zeros(count, 1).long())
                return (history, codes, torch.arange(count * 4).reshape(count, 4).float() + 1,
                        keys, PositiveIndex.from_sets([set() for _ in range(count)]).batch(
                            torch.arange(count)), torch.full((count,), 1 / 12), torch.ones(count))

        torch.set_num_threads(1)
        config_type = (generator_model.LazyGeneratorConfig if architecture == "lazy_decoder"
                       else generator_model.GeneratorConfig)
        cfg = config_type(size=4, vector_dim=4, d_model=16, heads=2, head_dim=8,
                          encoder_layers=0 if architecture == "lazy_decoder" else 1,
                          decoder_layers=1, ff=32, batch_size=3)
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            args = (Fixture(), cfg, 'cpu')
            complete = GeneratorSession(*args, root / 'continuous', identity={'fixture': 1})
            expected = [complete.step()['loss'] for _ in range(6)]
            first = GeneratorSession(*args, root / 'first', identity={'fixture': 1})
            actual = [first.step()['loss'] for _ in range(3)]
            checkpoint = first.save()
            saved_config = torch.load(checkpoint, weights_only=True, map_location="cpu")["config"]
            if architecture == "lazy_decoder":
                self.assertEqual(saved_config["architecture"], architecture)
            else:
                self.assertNotIn("architecture", saved_config)
            second = GeneratorSession(*args, root / 'second', identity={'fixture': 1},
                                      resume=checkpoint)
            actual.extend(second.step()['loss'] for _ in range(3))
            self.assertEqual(expected, actual)
            self.assertEqual(second.global_step, 6)
            for before, after in zip(complete.model.parameters(), second.model.parameters()):
                torch.testing.assert_close(before, after, rtol=0, atol=0)
            with self.assertRaisesRegex(ValueError, 'identity'):
                GeneratorSession(*args, root / 'wrong', identity={'fixture': 2}, resume=checkpoint)

    def test_evaluation_entry_preserves_sdk_metric(self):
        from lsvd.evaluation import evaluate
        from lsvd.generator_eval import evaluate_predictions
        from lsvd.two_tower import TowerConfig
        from lsvd.two_tower_data import synthetic
        catalog, _, data, _ = synthetic(TowerConfig(), user_count=8, item_count=900)
        predictions = {int(user): data.targets['item_id'][start:end]
                       for user, start, end in zip(data.user_ids, data.targets['offsets'],
                                                  data.targets['offsets'][1:])}
        expected = evaluate(data, predictions, model_name='full_sid', replicates=2)
        actual = evaluate_predictions(data, {'full_sid': predictions}, catalog.groups,
                                      replicates=2)['full_sid']
        self.assertEqual(actual['all'], expected.metrics)
        reduced = evaluate_predictions(data, {'full_sid': predictions}, catalog.groups,
                                       replicates=2, k=37)['full_sid']
        self.assertEqual({row['k'] for row in reduced['all']}, {37})

    def test_mixed_manifest_retains_existing_tower_entry(self):
        from lsvd.generator_model import GeneratorConfig
        from lsvd.generator_training import config_from_plan
        from lsvd.pre_rental_queue import load_plan
        tower = dict(id='mean', structure='mlp_mean', epochs=1,
                     seed=42, id_min_count=20, patience=3, precision='fp32')
        generator = dict(id='generator', kind='generator', seed=42, epochs=1, patience=3,
                         precision='fp32', history_mode='event', shared_head=True,
                         sid_bundle='sid', sid_sha256='a'*64, item_vectors='vectors',
                         item_vectors_sha256='b'*64)
        with tempfile.TemporaryDirectory() as folder:
            plan = Path(folder) / 'plan.json'
            plan.write_text(json.dumps({'runs': [tower, generator]}))
            loaded = load_plan(plan, 'cpu')
        self.assertEqual(loaded, [tower, generator])
        cfg = config_from_plan(loaded[1], SimpleNamespace(size=3),
                               SimpleNamespace(full=np.empty((2, 4))))
        self.assertEqual(cfg, GeneratorConfig(size=3, vector_dim=4, epochs=1,
                                              d_model=128, heads=6, head_dim=64,
                                              encoder_layers=4, decoder_layers=4, ff=1024,
                                              batch_size=1024, learning_rate=3e-4))

    def test_lazy_architecture_is_selected_from_queue_plan(self):
        from lsvd.generator_training import config_from_plan
        from lsvd.pre_rental_queue import load_plan

        run = dict(id='lazy', kind='generator', seed=42, epochs=1, patience=3,
                   precision='fp32', history_mode='event', shared_head=True,
                   sid_bundle='sid', sid_sha256='a'*64, item_vectors='vectors',
                   item_vectors_sha256='b'*64, architecture='lazy_decoder')
        with tempfile.TemporaryDirectory() as folder:
            plan = Path(folder) / 'plan.json'
            plan.write_text(json.dumps({'runs': [run]}))
            loaded, = load_plan(plan, 'cpu')
        cfg = config_from_plan(loaded, SimpleNamespace(size=3),
                               SimpleNamespace(full=np.empty((2, 4))))
        self.assertEqual(cfg.architecture, 'lazy_decoder')
        self.assertEqual((cfg.encoder_layers, cfg.decoder_layers), (0, 8))


def test_scaled_generator_plan_builds_model_and_checkpoints_learning_rate(tmp_path):
    from lsvd.generator_training import GENERATOR_RECIPE, GeneratorSession, config_from_plan
    from lsvd.pre_rental_queue import load_plan
    from lsvd.two_tower_checkpoint import load_generator_checkpoint

    scaling = dict(d_model=256, heads=8, head_dim=64, encoder_layers=4,
                   decoder_layers=4, ff=2048, batch_size=2048, learning_rate=5e-4)
    run = dict(id='scaled', kind='generator', seed=42, epochs=1, patience=3,
               precision='fp32', history_mode='event', shared_head=True,
               sid_bundle='sid', sid_sha256='a'*64, item_vectors='vectors',
               item_vectors_sha256='b'*64, recipe=GENERATOR_RECIPE, **scaling)
    plan = tmp_path / 'plan.json'
    plan.write_text(json.dumps({'runs': [run]}))
    loaded, = load_plan(plan, 'cpu')
    cfg = config_from_plan(loaded, SimpleNamespace(size=3),
                           SimpleNamespace(full=np.empty((2, 4))))
    dataset = SimpleNamespace(main_positions=np.arange(2))
    session = GeneratorSession(dataset, cfg, 'cpu', tmp_path / 'session',
                               identity={}, recipe=loaded['recipe'])

    encoder = session.model.transformer.encoder.layers
    decoder = session.model.transformer.decoder.layers
    assert len(encoder) == len(decoder) == 4
    for layer in (encoder[0], decoder[0]):
        assert (layer.self_attn.heads, layer.self_attn.head_dim) == (8, 64)
        assert layer.self_attn.in_proj_weight.shape == (1536, 256)
        assert layer.linear1.weight.shape == (2048, 256)
    assert session.optimizer.defaults['lr'] == 5e-4
    assert session.optimizer.param_groups[0]['lr'] == 5e-4 / 2000
    saved = load_generator_checkpoint(session.save(), mmap=True)
    assert {name: saved['config'][name] for name in scaling} == scaling
    assert saved['training_state']['recipe'] == GENERATOR_RECIPE
