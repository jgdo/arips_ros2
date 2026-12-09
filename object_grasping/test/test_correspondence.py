from types import SimpleNamespace

import torch

from object_grasping.correspondence import CcmpMatcher


def _stub_matcher():
    matcher = CcmpMatcher.__new__(CcmpMatcher)
    matcher._torch = torch
    matcher.use_amp = False
    calls = {'encoder': 0, 'final': 0}

    def encoder(image):
        calls['encoder'] += 1
        return ['features']

    def backbone(condition, target, n_aux_layers):
        encoded = [torch.zeros(1, 4, 2, 2), torch.ones(1, 4, 2, 2)]
        cls_tokens = [torch.zeros(1, 4), torch.ones(1, 4)]
        return encoded, cls_tokens, [None, None]

    def final(features):
        calls['final'] += 1
        return features[:, :1]

    matcher.model = SimpleNamespace(
        encoder=encoder,
        compute_conditional_feature=lambda features, mask: torch.zeros(1, 4, 1, 1),
        projector=lambda features: features,
        backbone=backbone,
        n_aux_layers=1,
        final=final,
        upsample_func=lambda features: features * 10,
        cls_branch=lambda token: token[:, :1],
    )
    return matcher, calls


def test_forward_decodes_only_the_last_backbone_layer():
    matcher, calls = _stub_matcher()
    image = torch.zeros(1, 3, 4, 4)
    mask = torch.zeros(1, 1, 4, 4)
    logits, cls_score = matcher._forward(image, mask, image)
    # The last encoded layer is all ones; decoding the auxiliary layer would
    # run `final` twice and could return its zeros.
    assert calls['final'] == 1
    assert torch.all(logits == 10)
    assert torch.all(cls_score == 1)


def test_forward_reuses_supplied_encoder_features():
    matcher, calls = _stub_matcher()
    image = torch.zeros(1, 3, 4, 4)
    mask = torch.zeros(1, 1, 4, 4)
    matcher._forward(image, mask, image, source_features=['cached'])
    assert calls['encoder'] == 0
