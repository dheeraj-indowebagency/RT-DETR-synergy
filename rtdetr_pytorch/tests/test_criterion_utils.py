import torch
import pytest

from conftest import load_module

crit_utils = load_module('criterion_utils', 'src/nn/criterion/utils.py')
format_target = crit_utils.format_target


class TestFormatTarget:
    def test_single_image_single_box(self):
        targets = [{
            'boxes': torch.tensor([[10.0, 20.0, 30.0, 40.0]]),
            'labels': torch.tensor([5]),
        }]
        result = format_target(targets)
        assert result.shape == (1, 6)
        assert result[0, 0] == 0
        assert result[0, 1] == 5

    def test_single_image_multiple_boxes(self):
        targets = [{
            'boxes': torch.tensor([
                [0.0, 0.0, 10.0, 10.0],
                [20.0, 20.0, 40.0, 40.0],
            ]),
            'labels': torch.tensor([1, 2]),
        }]
        result = format_target(targets)
        assert result.shape == (2, 6)
        assert (result[:, 0] == 0).all()

    def test_multiple_images(self):
        targets = [
            {
                'boxes': torch.tensor([[0.0, 0.0, 10.0, 10.0]]),
                'labels': torch.tensor([0]),
            },
            {
                'boxes': torch.tensor([[5.0, 5.0, 15.0, 15.0], [20.0, 20.0, 30.0, 30.0]]),
                'labels': torch.tensor([1, 3]),
            },
        ]
        result = format_target(targets)
        assert result.shape == (3, 6)
        assert result[0, 0] == 0
        assert result[1, 0] == 1
        assert result[2, 0] == 1

    def test_box_format_conversion(self):
        targets = [{
            'boxes': torch.tensor([[0.0, 0.0, 10.0, 20.0]]),
            'labels': torch.tensor([0]),
        }]
        result = format_target(targets)
        assert torch.allclose(result[0, 2], torch.tensor(5.0), atol=1e-4)
        assert torch.allclose(result[0, 3], torch.tensor(10.0), atol=1e-4)
        assert torch.allclose(result[0, 4], torch.tensor(10.0), atol=1e-4)
        assert torch.allclose(result[0, 5], torch.tensor(20.0), atol=1e-4)
