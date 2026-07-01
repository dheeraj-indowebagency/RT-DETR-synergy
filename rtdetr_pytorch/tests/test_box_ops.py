import torch
import pytest

from conftest import load_module

box_ops = load_module('box_ops', 'src/zoo/rtdetr/box_ops.py')

box_cxcywh_to_xyxy = box_ops.box_cxcywh_to_xyxy
box_xyxy_to_cxcywh = box_ops.box_xyxy_to_cxcywh
box_iou = box_ops.box_iou
generalized_box_iou = box_ops.generalized_box_iou
masks_to_boxes = box_ops.masks_to_boxes


class TestBoxCxcywhToXyxy:
    def test_single_box(self):
        box = torch.tensor([[0.5, 0.5, 0.2, 0.4]])
        result = box_cxcywh_to_xyxy(box)
        expected = torch.tensor([[0.4, 0.3, 0.6, 0.7]])
        assert torch.allclose(result, expected, atol=1e-6)

    def test_batch_of_boxes(self):
        boxes = torch.tensor([
            [0.5, 0.5, 1.0, 1.0],
            [0.0, 0.0, 0.2, 0.2],
        ])
        result = box_cxcywh_to_xyxy(boxes)
        expected = torch.tensor([
            [0.0, 0.0, 1.0, 1.0],
            [-0.1, -0.1, 0.1, 0.1],
        ])
        assert torch.allclose(result, expected, atol=1e-6)

    def test_zero_size_box(self):
        box = torch.tensor([[0.5, 0.5, 0.0, 0.0]])
        result = box_cxcywh_to_xyxy(box)
        expected = torch.tensor([[0.5, 0.5, 0.5, 0.5]])
        assert torch.allclose(result, expected, atol=1e-6)

    def test_3d_input(self):
        boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.4]]])
        result = box_cxcywh_to_xyxy(boxes)
        assert result.shape == (1, 1, 4)
        expected = torch.tensor([[[0.4, 0.3, 0.6, 0.7]]])
        assert torch.allclose(result, expected, atol=1e-6)


class TestBoxXyxyToCxcywh:
    def test_single_box(self):
        box = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
        result = box_xyxy_to_cxcywh(box)
        expected = torch.tensor([[0.5, 0.5, 1.0, 1.0]])
        assert torch.allclose(result, expected, atol=1e-6)

    def test_roundtrip(self):
        original = torch.tensor([[0.3, 0.4, 0.6, 0.8]])
        converted = box_cxcywh_to_xyxy(original)
        roundtrip = box_xyxy_to_cxcywh(converted)
        assert torch.allclose(roundtrip, original, atol=1e-6)

    def test_batch_roundtrip(self):
        original = torch.rand(10, 4)
        converted = box_cxcywh_to_xyxy(original)
        roundtrip = box_xyxy_to_cxcywh(converted)
        assert torch.allclose(roundtrip, original, atol=1e-5)


class TestBoxIou:
    def test_identical_boxes(self):
        boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
        iou, union = box_iou(boxes, boxes)
        assert torch.allclose(iou, torch.tensor([[1.0]]), atol=1e-6)

    def test_non_overlapping_boxes(self):
        boxes1 = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
        boxes2 = torch.tensor([[2.0, 2.0, 3.0, 3.0]])
        iou, union = box_iou(boxes1, boxes2)
        assert torch.allclose(iou, torch.tensor([[0.0]]), atol=1e-6)
        assert torch.allclose(union, torch.tensor([[2.0]]), atol=1e-6)

    def test_partial_overlap(self):
        boxes1 = torch.tensor([[0.0, 0.0, 2.0, 2.0]])
        boxes2 = torch.tensor([[1.0, 1.0, 3.0, 3.0]])
        iou, union = box_iou(boxes1, boxes2)
        expected_iou = torch.tensor([[1.0 / 7.0]])
        assert torch.allclose(iou, expected_iou, atol=1e-6)

    def test_pairwise_output_shape(self):
        boxes1 = torch.tensor([[0.0, 0.0, 1.0, 1.0], [2.0, 2.0, 3.0, 3.0]])
        boxes2 = torch.tensor([[0.5, 0.5, 1.5, 1.5], [2.5, 2.5, 3.5, 3.5], [4.0, 4.0, 5.0, 5.0]])
        iou, union = box_iou(boxes1, boxes2)
        assert iou.shape == (2, 3)
        assert union.shape == (2, 3)

    def test_contained_box(self):
        boxes1 = torch.tensor([[0.0, 0.0, 4.0, 4.0]])
        boxes2 = torch.tensor([[1.0, 1.0, 2.0, 2.0]])
        iou, union = box_iou(boxes1, boxes2)
        expected_iou = torch.tensor([[1.0 / 16.0]])
        assert torch.allclose(iou, expected_iou, atol=1e-6)


class TestGeneralizedBoxIou:
    def test_identical_boxes(self):
        boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
        giou = generalized_box_iou(boxes, boxes)
        assert torch.allclose(giou, torch.tensor([[1.0]]), atol=1e-6)

    def test_non_overlapping_boxes(self):
        boxes1 = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
        boxes2 = torch.tensor([[2.0, 2.0, 3.0, 3.0]])
        giou = generalized_box_iou(boxes1, boxes2)
        expected = torch.tensor([[0.0 - (9.0 - 2.0) / 9.0]])
        assert torch.allclose(giou, expected, atol=1e-6)

    def test_giou_range(self):
        boxes1 = torch.tensor([[0.0, 0.0, 1.0, 1.0], [0.0, 0.0, 2.0, 2.0]])
        boxes2 = torch.tensor([[0.5, 0.5, 1.5, 1.5], [10.0, 10.0, 11.0, 11.0]])
        giou = generalized_box_iou(boxes1, boxes2)
        assert (giou >= -1.0).all() and (giou <= 1.0).all()

    def test_pairwise_shape(self):
        boxes1 = torch.tensor([[0.0, 0.0, 1.0, 1.0], [2.0, 2.0, 3.0, 3.0]])
        boxes2 = torch.tensor([[0.5, 0.5, 1.5, 1.5]])
        giou = generalized_box_iou(boxes1, boxes2)
        assert giou.shape == (2, 1)


class TestMasksToBoxes:
    def test_empty_masks(self):
        masks = torch.zeros(0, 10, 10)
        result = masks_to_boxes(masks)
        assert result.shape == (0, 4)

    def test_single_mask(self):
        mask = torch.zeros(1, 10, 10)
        mask[0, 2:5, 3:7] = 1.0
        result = masks_to_boxes(mask)
        assert result.shape == (1, 4)
        assert result[0, 0] == 3.0  # x_min
        assert result[0, 1] == 2.0  # y_min
        assert result[0, 2] == 6.0  # x_max
        assert result[0, 3] == 4.0  # y_max

    def test_full_mask(self):
        mask = torch.ones(1, 8, 8)
        result = masks_to_boxes(mask)
        assert result[0, 0] == 0.0
        assert result[0, 1] == 0.0
        assert result[0, 2] == 7.0
        assert result[0, 3] == 7.0

    def test_multiple_masks(self):
        masks = torch.zeros(2, 10, 10)
        masks[0, 1:4, 2:6] = 1.0
        masks[1, 5:8, 3:9] = 1.0
        result = masks_to_boxes(masks)
        assert result.shape == (2, 4)
