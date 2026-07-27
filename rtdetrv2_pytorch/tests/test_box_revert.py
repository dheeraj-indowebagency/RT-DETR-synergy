import torch
import pytest

from conftest import load_module

box_revert_mod = load_module('box_revert', 'src/nn/postprocessor/box_revert.py')
box_revert = box_revert_mod.box_revert
BoxProcessFormat = box_revert_mod.BoxProcessFormat


class TestBoxProcessFormat:
    def test_enum_values(self):
        assert BoxProcessFormat.RESIZE.value == 1
        assert BoxProcessFormat.RESIZE_KEEP_RATIO.value == 2
        assert BoxProcessFormat.RESIZE_KEEP_RATIO_PADDING.value == 3


class TestBoxRevert:
    def test_basic_resize(self):
        boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.2]]])
        eval_sizes = torch.tensor([[640.0, 640.0]])
        result = box_revert(
            boxes,
            eval_sizes=eval_sizes,
            in_fmt='cxcywh',
            out_fmt='xyxy',
            normalized=True,
        )
        assert result.shape == (1, 1, 4)
        assert torch.isfinite(result).all()

    def test_no_normalization(self):
        boxes = torch.tensor([[[100.0, 100.0, 50.0, 50.0]]])
        result = box_revert(
            boxes,
            in_fmt='cxcywh',
            out_fmt='xyxy',
            normalized=False,
        )
        assert result.shape == (1, 1, 4)

    def test_with_orig_sizes(self):
        boxes = torch.tensor([[[0.5, 0.5, 0.4, 0.4]]])
        eval_sizes = torch.tensor([[640.0, 640.0]])
        orig_sizes = torch.tensor([[1280.0, 720.0]])

        result = box_revert(
            boxes,
            orig_sizes=orig_sizes,
            eval_sizes=eval_sizes,
            in_fmt='cxcywh',
            out_fmt='xyxy',
            normalized=True,
        )
        assert result.shape == (1, 1, 4)
        assert torch.isfinite(result).all()

    def test_xyxy_format_input(self):
        boxes = torch.tensor([[[100.0, 100.0, 200.0, 200.0]]])
        result = box_revert(
            boxes,
            in_fmt='xyxy',
            out_fmt='xyxy',
            normalized=False,
        )
        assert result.shape == (1, 1, 4)

    def test_with_inpt_sizes(self):
        boxes = torch.tensor([[[0.5, 0.5, 0.2, 0.2]]])
        eval_sizes = torch.tensor([[640.0, 640.0]])
        orig_sizes = torch.tensor([[1280.0, 720.0]])
        inpt_sizes = torch.tensor([[600.0, 400.0]])

        result = box_revert(
            boxes,
            orig_sizes=orig_sizes,
            eval_sizes=eval_sizes,
            inpt_sizes=inpt_sizes,
            in_fmt='cxcywh',
            out_fmt='xyxy',
            normalized=True,
        )
        assert result.shape == (1, 1, 4)
        assert torch.isfinite(result).all()

    def test_batch(self):
        boxes = torch.rand(3, 10, 4)
        eval_sizes = torch.tensor([[640.0, 640.0], [800.0, 800.0], [320.0, 320.0]])
        result = box_revert(
            boxes,
            eval_sizes=eval_sizes,
            in_fmt='cxcywh',
            out_fmt='xyxy',
            normalized=True,
        )
        assert result.shape == (3, 10, 4)

    def test_invalid_format_raises(self):
        boxes = torch.rand(1, 1, 4)
        with pytest.raises(AssertionError):
            box_revert(boxes, in_fmt='invalid', out_fmt='xyxy')
