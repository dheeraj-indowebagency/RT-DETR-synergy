import torch
import torch.nn as nn
import pytest

from conftest import load_module

common = load_module('backbone_common', 'src/nn/backbone/common.py')
ConvNormLayer = common.ConvNormLayer
FrozenBatchNorm2d = common.FrozenBatchNorm2d
get_activation = common.get_activation


class TestConvNormLayer:
    def test_output_shape(self):
        layer = ConvNormLayer(3, 16, kernel_size=3, stride=1)
        x = torch.randn(1, 3, 32, 32)
        out = layer(x)
        assert out.shape == (1, 16, 32, 32)

    def test_stride_2(self):
        layer = ConvNormLayer(3, 16, kernel_size=3, stride=2)
        x = torch.randn(1, 3, 32, 32)
        out = layer(x)
        assert out.shape == (1, 16, 16, 16)

    def test_with_activation(self):
        layer = ConvNormLayer(3, 16, kernel_size=3, stride=1, act='relu')
        x = torch.randn(1, 3, 8, 8)
        out = layer(x)
        assert (out >= 0).all()

    def test_without_activation(self):
        layer = ConvNormLayer(3, 16, kernel_size=3, stride=1, act=None)
        x = torch.randn(1, 3, 8, 8)
        out = layer(x)
        assert out.shape == (1, 16, 8, 8)

    def test_kernel_size_1(self):
        layer = ConvNormLayer(16, 32, kernel_size=1, stride=1)
        x = torch.randn(1, 16, 8, 8)
        out = layer(x)
        assert out.shape == (1, 32, 8, 8)


class TestFrozenBatchNorm2d:
    def test_output_shape(self):
        fbn = FrozenBatchNorm2d(16)
        x = torch.randn(2, 16, 8, 8)
        out = fbn(x)
        assert out.shape == (2, 16, 8, 8)

    def test_no_gradients(self):
        fbn = FrozenBatchNorm2d(16)
        x = torch.randn(2, 16, 8, 8)
        fbn(x)
        for buf in fbn.buffers():
            assert not buf.requires_grad

    def test_deterministic(self):
        fbn = FrozenBatchNorm2d(16)
        x = torch.randn(2, 16, 8, 8)
        out1 = fbn(x)
        out2 = fbn(x)
        assert torch.allclose(out1, out2)

    def test_extra_repr(self):
        fbn = FrozenBatchNorm2d(32, eps=1e-5)
        repr_str = fbn.extra_repr()
        assert '32' in repr_str

    def test_initial_values(self):
        fbn = FrozenBatchNorm2d(8)
        x = torch.randn(1, 8, 4, 4)
        out = fbn(x)
        assert torch.allclose(out, x, atol=1e-3)

    def test_load_from_state_dict_strips_num_batches(self):
        fbn = FrozenBatchNorm2d(4)
        state = {
            'weight': torch.ones(4),
            'bias': torch.zeros(4),
            'running_mean': torch.zeros(4),
            'running_var': torch.ones(4),
            'num_batches_tracked': torch.tensor(100),
        }
        fbn._load_from_state_dict(state, '', {}, True, [], [], [])


class TestGetActivation:
    def test_relu(self):
        act = get_activation('relu')
        assert isinstance(act, nn.ReLU)

    def test_silu(self):
        act = get_activation('silu')
        assert isinstance(act, nn.SiLU)

    def test_gelu(self):
        act = get_activation('gelu')
        assert isinstance(act, nn.GELU)

    def test_leaky_relu(self):
        act = get_activation('leaky_relu')
        assert isinstance(act, nn.LeakyReLU)

    def test_invalid_raises(self):
        with pytest.raises(RuntimeError):
            get_activation('nonexistent')

    def test_inplace_flag(self):
        act = get_activation('relu', inpace=True)
        assert act.inplace is True
        act = get_activation('relu', inpace=False)
        assert act.inplace is False
