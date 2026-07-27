import torch
import pytest

from conftest import load_module

box_ops = load_module('v2_box_ops', 'src/misc/box_ops.py')

generalized_box_iou = box_ops.generalized_box_iou
elementwise_box_iou = box_ops.elementwise_box_iou
elementwise_generalized_box_iou = box_ops.elementwise_generalized_box_iou
check_point_inside_box = box_ops.check_point_inside_box
point_box_distance = box_ops.point_box_distance
point_distance_box = box_ops.point_distance_box


class TestGeneralizedBoxIou:
    def test_identical_boxes(self):
        boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
        giou = generalized_box_iou(boxes, boxes)
        assert torch.allclose(giou, torch.tensor([[1.0]]), atol=1e-5)

    def test_non_overlapping(self):
        boxes1 = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
        boxes2 = torch.tensor([[2.0, 2.0, 3.0, 3.0]])
        giou = generalized_box_iou(boxes1, boxes2)
        assert (giou < 0).all()

    def test_pairwise_shape(self):
        boxes1 = torch.tensor([[0.0, 0.0, 1.0, 1.0], [2.0, 2.0, 4.0, 4.0]])
        boxes2 = torch.tensor([[0.5, 0.5, 1.5, 1.5]])
        giou = generalized_box_iou(boxes1, boxes2)
        assert giou.shape == (2, 1)


class TestElementwiseBoxIou:
    def test_identical_boxes(self):
        boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0], [2.0, 2.0, 3.0, 3.0]])
        iou, union = elementwise_box_iou(boxes, boxes)
        assert torch.allclose(iou, torch.ones(2), atol=1e-6)

    def test_non_overlapping(self):
        boxes1 = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
        boxes2 = torch.tensor([[2.0, 2.0, 3.0, 3.0]])
        iou, union = elementwise_box_iou(boxes1, boxes2)
        assert torch.allclose(iou, torch.tensor([0.0]), atol=1e-6)
        assert torch.allclose(union, torch.tensor([2.0]), atol=1e-6)

    def test_partial_overlap(self):
        boxes1 = torch.tensor([[0.0, 0.0, 2.0, 2.0]])
        boxes2 = torch.tensor([[1.0, 1.0, 3.0, 3.0]])
        iou, union = elementwise_box_iou(boxes1, boxes2)
        expected_iou = torch.tensor([1.0 / 7.0])
        assert torch.allclose(iou, expected_iou, atol=1e-6)

    def test_output_shapes(self):
        n = 5
        boxes1 = torch.rand(n, 4)
        boxes1[:, 2:] += boxes1[:, :2]
        iou, union = elementwise_box_iou(boxes1, boxes1)
        assert iou.shape == (n,)
        assert union.shape == (n,)


class TestElementwiseGeneralizedBoxIou:
    def test_identical_boxes(self):
        boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0], [2.0, 2.0, 4.0, 4.0]])
        giou = elementwise_generalized_box_iou(boxes, boxes)
        assert torch.allclose(giou, torch.ones(2), atol=1e-6)

    def test_non_overlapping(self):
        boxes1 = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
        boxes2 = torch.tensor([[2.0, 2.0, 3.0, 3.0]])
        giou = elementwise_generalized_box_iou(boxes1, boxes2)
        assert (giou < 0).all()

    def test_range(self):
        boxes1 = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
        boxes2 = torch.tensor([[0.5, 0.5, 1.5, 1.5]])
        giou = elementwise_generalized_box_iou(boxes1, boxes2)
        assert (giou >= -1.0).all() and (giou <= 1.0).all()


class TestCheckPointInsideBox:
    def test_point_inside(self):
        points = torch.tensor([[0.5, 0.5]])
        boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
        mask = check_point_inside_box(points, boxes)
        assert mask.shape == (1, 1)
        assert mask[0, 0].item() is True

    def test_point_outside(self):
        points = torch.tensor([[2.0, 2.0]])
        boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
        mask = check_point_inside_box(points, boxes)
        assert mask[0, 0].item() is False

    def test_multiple_points_boxes(self):
        points = torch.tensor([[0.5, 0.5], [2.0, 2.0], [1.5, 1.5]])
        boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0], [1.0, 1.0, 2.0, 2.0]])
        mask = check_point_inside_box(points, boxes)
        assert mask.shape == (3, 2)
        assert mask[0, 0].item() is True
        assert mask[0, 1].item() is False
        assert mask[1, 0].item() is False
        assert mask[2, 1].item() is True

    def test_point_on_boundary(self):
        points = torch.tensor([[0.0, 0.0]])
        boxes = torch.tensor([[0.0, 0.0, 1.0, 1.0]])
        mask = check_point_inside_box(points, boxes)
        assert mask[0, 0].item() is False


class TestPointBoxDistance:
    def test_center_point(self):
        boxes = torch.tensor([[0.0, 0.0, 2.0, 2.0]])
        points = torch.tensor([[1.0, 1.0]])
        dist = point_box_distance(points, boxes)
        expected = torch.tensor([[1.0, 1.0, 1.0, 1.0]])
        assert torch.allclose(dist, expected, atol=1e-6)

    def test_corner_point(self):
        boxes = torch.tensor([[0.0, 0.0, 4.0, 4.0]])
        points = torch.tensor([[0.0, 0.0]])
        dist = point_box_distance(points, boxes)
        expected = torch.tensor([[0.0, 0.0, 4.0, 4.0]])
        assert torch.allclose(dist, expected, atol=1e-6)

    def test_shape(self):
        boxes = torch.rand(10, 4)
        points = torch.rand(10, 2)
        dist = point_box_distance(points, boxes)
        assert dist.shape == (10, 4)


class TestPointDistanceBox:
    def test_basic(self):
        points = torch.tensor([[1.0, 1.0]])
        distances = torch.tensor([[1.0, 1.0, 1.0, 1.0]])
        boxes = point_distance_box(points, distances)
        expected = torch.tensor([[0.0, 0.0, 2.0, 2.0]])
        assert torch.allclose(boxes, expected, atol=1e-6)

    def test_roundtrip_with_point_box_distance(self):
        boxes_orig = torch.tensor([[2.0, 3.0, 6.0, 8.0]])
        points = torch.tensor([[4.0, 5.0]])
        distances = point_box_distance(points, boxes_orig)
        boxes_recovered = point_distance_box(points, distances)
        assert torch.allclose(boxes_recovered, boxes_orig, atol=1e-6)

    def test_shape(self):
        points = torch.rand(5, 2)
        distances = torch.rand(5, 4)
        boxes = point_distance_box(points, distances)
        assert boxes.shape == (5, 4)
