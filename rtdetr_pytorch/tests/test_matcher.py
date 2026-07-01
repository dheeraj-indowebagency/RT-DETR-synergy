import torch
import pytest
import sys
import importlib.util
import os

from conftest import load_module

# Pre-load box_ops since matcher imports from it
box_ops = load_module('src.zoo.rtdetr.box_ops', 'src/zoo/rtdetr/box_ops.py')

# We need a mock 'src.core' with a register decorator
import types
core_mock = types.ModuleType('src.core')
core_mock.register = lambda cls: cls  # no-op decorator
sys.modules['src.core'] = core_mock
sys.modules['src'] = types.ModuleType('src')
sys.modules['src'].core = core_mock

# Now load matcher (it imports from src.core and .box_ops)
matcher_mod = load_module('src.zoo.rtdetr.matcher', 'src/zoo/rtdetr/matcher.py')
HungarianMatcher = matcher_mod.HungarianMatcher


class TestHungarianMatcher:
    def _make_matcher(self, use_focal_loss=False):
        weight_dict = {'cost_class': 1.0, 'cost_bbox': 1.0, 'cost_giou': 1.0}
        return HungarianMatcher(weight_dict, use_focal_loss=use_focal_loss)

    def test_basic_matching(self):
        matcher = self._make_matcher(use_focal_loss=False)
        bs, num_queries, num_classes = 1, 10, 5
        outputs = {
            'pred_logits': torch.randn(bs, num_queries, num_classes + 1),
            'pred_boxes': torch.rand(bs, num_queries, 4),
        }
        targets = [{
            'labels': torch.tensor([0, 2]),
            'boxes': torch.rand(2, 4),
        }]

        indices = matcher(outputs, targets)
        assert len(indices) == bs
        src_idx, tgt_idx = indices[0]
        assert len(src_idx) == len(tgt_idx) == 2
        assert len(set(src_idx.tolist())) == 2
        assert set(tgt_idx.tolist()) == {0, 1}

    def test_focal_loss_matching(self):
        matcher = self._make_matcher(use_focal_loss=True)
        bs, num_queries, num_classes = 1, 10, 5
        outputs = {
            'pred_logits': torch.randn(bs, num_queries, num_classes),
            'pred_boxes': torch.rand(bs, num_queries, 4),
        }
        targets = [{
            'labels': torch.tensor([1, 3]),
            'boxes': torch.rand(2, 4),
        }]

        indices = matcher(outputs, targets)
        assert len(indices) == bs
        src_idx, tgt_idx = indices[0]
        assert len(src_idx) == 2

    def test_batch_matching(self):
        matcher = self._make_matcher(use_focal_loss=True)
        bs, num_queries, num_classes = 3, 20, 10
        outputs = {
            'pred_logits': torch.randn(bs, num_queries, num_classes),
            'pred_boxes': torch.rand(bs, num_queries, 4),
        }
        targets = [
            {'labels': torch.tensor([0, 1, 2]), 'boxes': torch.rand(3, 4)},
            {'labels': torch.tensor([5]), 'boxes': torch.rand(1, 4)},
            {'labels': torch.tensor([3, 7]), 'boxes': torch.rand(2, 4)},
        ]

        indices = matcher(outputs, targets)
        assert len(indices) == bs
        assert len(indices[0][0]) == 3
        assert len(indices[1][0]) == 1
        assert len(indices[2][0]) == 2

    def test_single_target(self):
        matcher = self._make_matcher(use_focal_loss=True)
        bs, num_queries, num_classes = 1, 5, 3
        outputs = {
            'pred_logits': torch.randn(bs, num_queries, num_classes),
            'pred_boxes': torch.rand(bs, num_queries, 4),
        }
        targets = [{'labels': torch.tensor([1]), 'boxes': torch.rand(1, 4)}]

        indices = matcher(outputs, targets)
        src_idx, tgt_idx = indices[0]
        assert len(src_idx) == 1
        assert tgt_idx.item() == 0

    def test_all_costs_zero_raises(self):
        weight_dict = {'cost_class': 0, 'cost_bbox': 0, 'cost_giou': 0}
        with pytest.raises(AssertionError):
            HungarianMatcher(weight_dict)

    def test_no_grad_context(self):
        matcher = self._make_matcher(use_focal_loss=True)
        outputs = {
            'pred_logits': torch.randn(1, 5, 3, requires_grad=True),
            'pred_boxes': torch.rand(1, 5, 4, requires_grad=True),
        }
        targets = [{'labels': torch.tensor([0]), 'boxes': torch.rand(1, 4)}]
        indices = matcher(outputs, targets)
        for src_idx, tgt_idx in indices:
            assert not src_idx.requires_grad
            assert not tgt_idx.requires_grad
