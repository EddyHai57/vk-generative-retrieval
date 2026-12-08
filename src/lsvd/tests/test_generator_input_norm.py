from dataclasses import asdict
import json
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from lsvd.generator_model import GeneratorConfig, GeneratorModel
from lsvd.generator_training import GeneratorSession, validation_loss
from lsvd.pre_rental_queue import load_plan
from test_generator_model import history
from vkgr.tiger_arch import _Core


CONFIG = GeneratorConfig(size=7, vector_dim=4, d_model=8, heads=2, head_dim=4,
                         encoder_layers=1, decoder_layers=1, ff=16, batch_size=2)


def test_input_norm_preserves_initialization_and_masks_padding():
    torch.manual_seed(123)
    base = GeneratorModel(CONFIG)
    torch.manual_seed(123)
    model = GeneratorModel(CONFIG, input_norm=True).eval()
    old, new = base.state_dict(), model.state_dict()
    assert list(new) == [*old, 'input_norm.weight', 'input_norm.bias']
    assert all(torch.equal(old[key], new[key]) for key in old)
    assert 'input_norm' not in asdict(model.config)
    model.input_norm.bias.data.fill_(2.)
    sent = []
    hook = model.transformer.encoder.layers[0].register_forward_pre_hook(
        lambda _module, args: sent.append(args[0].detach()))
    memory, padding = model.encode(history([[True, False], [False, False]]))
    hook.remove()
    assert (sent[0][padding] == 0).all()
    assert not torch.equal(sent[0][~padding], base._embed_history(history([[True, False], [False, False]]))[0][~padding])
    assert torch.isfinite(memory).all()


def test_resume_checks_input_norm_in_both_directions(tmp_path):
    dataset = SimpleNamespace(main_positions=np.arange(2))
    for flag in (False, True):
        first = GeneratorSession(dataset, CONFIG, 'cpu', tmp_path / f'first-{flag}',
                                 identity={}, input_norm=flag)
        checkpoint = first.save()
        state = torch.load(checkpoint, weights_only=True)['training_state']
        assert state.get('input_norm', False) is flag
        resume = GeneratorSession(dataset, CONFIG, 'cpu', tmp_path / f'same-{flag}',
                                  identity={}, input_norm=flag, resume=checkpoint)
        assert resume.input_norm is flag
        with pytest.raises(ValueError, match='input_norm'):
            GeneratorSession(dataset, CONFIG, 'cpu', tmp_path / f'wrong-{flag}',
                             identity={}, input_norm=not flag, resume=checkpoint)


def test_validation_logs_scaled_masked_attention_and_preserves_loss_and_rng():
    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.transformer = _Core(2, 1, 2, 1, 1, 4, .1)
            self.lazy_decoder = None
            encoder = self.transformer.encoder.layers[0].self_attn
            decoder = self.transformer.decoder.layers[0].self_attn
            with torch.no_grad():
                encoder.in_proj_weight.copy_(torch.eye(2).repeat(3, 1))
                encoder.in_proj_bias.zero_()
                decoder.in_proj_weight.copy_(torch.tensor([[1.,0.],[0.,0.],
                                                          [0.,1.],[0.,0.],[1.,0.],[0.,1.]]))
                decoder.in_proj_bias.zero_()

        def sid_loss(self, x, _codes):
            encoder = self.transformer.encoder.layers[0].self_attn
            decoder = self.transformer.decoder.layers[0].self_attn
            tokens = torch.tensor([[[1.,0.],[0.,10.]]])
            a = encoder(x, x, torch.tensor([[False, False, True]]))
            return a.mean() + decoder(tokens, tokens, is_causal=True).mean()

    session = SimpleNamespace(
        model=Model(), device='cpu', precision='fp32',
        dataset=SimpleNamespace(query_batch=lambda _: torch.tensor([[[0.,1.],[0.,2.],[100.,0.]]]),
                                sid=SimpleNamespace(ids=np.array([1]),codes=np.zeros((1,3)))))
    rng = torch.random.get_rng_state()
    baseline = validation_loss(session, [(0, 1)], 1)
    logits = {}
    assert validation_loss(session, [(0, 1)], 1, logits=logits) == baseline
    assert logits == {'encoder0_max_logit': 4./math.sqrt(2), 'decoder0_max_logit': 0.}
    assert torch.equal(rng, torch.random.get_rng_state())


def test_plan_validation_checks_input_norm(tmp_path):
    run = dict(id='event', kind='generator', seed=42, epochs=4, patience=3,
               precision='fp32', history_mode='event', shared_head=True,
               sid_bundle='sid',sid_sha256='a'*64,item_vectors='vectors',item_vectors_sha256='b'*64)
    plan = tmp_path/'plan.json'
    for options in ({'input_norm': True}, {'input_norm': False, 'architecture': 'lazy_decoder'}):
        entry = dict(run, **options)
        plan.write_text(json.dumps({'runs': [entry]}))
        assert load_plan(plan, 'cpu') == [entry]
    for options in ({'input_norm': 1}, {'input_norm': 'true'},
                    {'input_norm': True, 'architecture': 'lazy_decoder'}):
        plan.write_text(json.dumps({'runs': [dict(run, **options)]}))
        with pytest.raises(ValueError, match='input_norm'):
            load_plan(plan, 'cpu')
