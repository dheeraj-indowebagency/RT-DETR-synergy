import torch
import pytest
import sys
import types

# Mock src.core before importing postprocessor
core_mock = types.ModuleType('src.core')
core_mock.register = lambda cls: cls
if 'src' not in sys.modules:
    sys.modules['src'] = types.ModuleType('src')
sys.modules['src.core'] = core_mock
sys.modules['src'].core = core_mock

from conftest import load_module

pp_mod = load_module('src.zoo.rtdetr.rtdetr_postprocessor', 'src/zoo/rtdetr/rtdetr_postprocessor.py')
RTDETRPostProcessor = pp_mod.RTDETRPostProcessor


class TestRTDETRPostProcessor:
    def test_focal_loss_output_format(self):
        pp = RTDETRPostProcessor(num_classes=80, use_focal_loss=True, num_top_queries=10)
        bs, num_queries = 2, 50
        outputs = {
            'pred_logits': torch.randn(bs, num_queries, 80),
            'pred_boxes': torch.rand(bs, num_queries, 4),
        }
        orig_target_sizes = torch.tensor([[640, 480], [800, 600]], dtype=torch.float)

        results = pp(outputs, orig_target_sizes)
        assert len(results) == bs
        for r in results:
            assert 'labels' in r
            assert 'boxes' in r
            assert 'scores' in r
            assert r['labels'].shape[0] == 10
            assert r['boxes'].shape == (10, 4)
            assert r['scores'].shape[0] == 10

    def test_softmax_mode(self):
        pp = RTDETRPostProcessor(num_classes=5, use_focal_loss=False, num_top_queries=3)
        bs, num_queries = 1, 10
        outputs = {
            'pred_logits': torch.randn(bs, num_queries, 6),
            'pred_boxes': torch.rand(bs, num_queries, 4),
        }
        orig_target_sizes = torch.tensor([[640, 480]], dtype=torch.float)

        results = pp(outputs, orig_target_sizes)
        assert len(results) == 1
        assert results[0]['labels'].shape[0] == 3
        assert results[0]['boxes'].shape == (3, 4)

    def test_scores_non_negative(self):
        pp = RTDETRPostProcessor(num_classes=80, use_focal_loss=True, num_top_queries=5)
        outputs = {
            'pred_logits': torch.randn(1, 20, 80),
            'pred_boxes': torch.rand(1, 20, 4),
        }
        orig_target_sizes = torch.tensor([[640, 480]], dtype=torch.float)

        results = pp(outputs, orig_target_sizes)
        assert (results[0]['scores'] >= 0).all()

    def test_labels_in_range(self):
        num_classes = 10
        pp = RTDETRPostProcessor(num_classes=num_classes, use_focal_loss=True, num_top_queries=5)
        outputs = {
            'pred_logits': torch.randn(1, 20, num_classes),
            'pred_boxes': torch.rand(1, 20, 4),
        }
        orig_target_sizes = torch.tensor([[640, 480]], dtype=torch.float)

        results = pp(outputs, orig_target_sizes)
        assert (results[0]['labels'] >= 0).all()
        assert (results[0]['labels'] < num_classes).all()

    def test_deploy_mode(self):
        pp = RTDETRPostProcessor(num_classes=80, use_focal_loss=True, num_top_queries=5)
        pp.deploy()
        assert pp.deploy_mode is True

        outputs = {
            'pred_logits': torch.randn(1, 20, 80),
            'pred_boxes': torch.rand(1, 20, 4),
        }
        orig_target_sizes = torch.tensor([[640, 480]], dtype=torch.float)

        labels, boxes, scores = pp(outputs, orig_target_sizes)
        assert labels.shape[1] == 5
        assert boxes.shape[1] == 5
        assert scores.shape[1] == 5

    def test_extra_repr(self):
        pp = RTDETRPostProcessor(num_classes=80, use_focal_loss=True, num_top_queries=300)
        repr_str = pp.extra_repr()
        assert 'use_focal_loss=True' in repr_str
        assert 'num_classes=80' in repr_str
        assert 'num_top_queries=300' in repr_str

    def test_iou_types(self):
        pp = RTDETRPostProcessor()
        assert pp.iou_types == ('bbox',)

    def test_boxes_finite(self):
        pp = RTDETRPostProcessor(num_classes=2, use_focal_loss=True, num_top_queries=1)
        outputs = {
            'pred_logits': torch.tensor([[[10.0, -10.0]]]),
            'pred_boxes': torch.tensor([[[0.5, 0.5, 0.5, 0.5]]]),
        }
        orig_target_sizes = torch.tensor([[100.0, 200.0]])

        results = pp(outputs, orig_target_sizes)
        boxes = results[0]['boxes']
        assert boxes.shape == (1, 4)
        assert torch.isfinite(boxes).all()
