import torch
import torch.nn as nn
import math
import pytest

from conftest import load_module

utils = load_module('rtdetr_utils', 'src/zoo/rtdetr/utils.py')

inverse_sigmoid = utils.inverse_sigmoid
bias_init_with_prob = utils.bias_init_with_prob
get_activation = utils.get_activation
deformable_attention_core_func = utils.deformable_attention_core_func


class TestInverseSigmoid:
    def test_mid_value(self):
        x = torch.tensor([0.5])
        result = inverse_sigmoid(x)
        assert torch.allclose(result, torch.tensor([0.0]), atol=1e-4)

    def test_high_value(self):
        x = torch.tensor([0.9])
        result = inverse_sigmoid(x)
        expected = torch.log(torch.tensor([0.9]) / torch.tensor([0.1]))
        assert torch.allclose(result, expected, atol=1e-4)

    def test_low_value(self):
        x = torch.tensor([0.1])
        result = inverse_sigmoid(x)
        expected = torch.log(torch.tensor([0.1]) / torch.tensor([0.9]))
        assert torch.allclose(result, expected, atol=1e-4)

    def test_clipping_negative(self):
        x = torch.tensor([-0.5])
        result = inverse_sigmoid(x)
        assert torch.isfinite(result).all()

    def test_clipping_above_one(self):
        x = torch.tensor([1.5])
        result = inverse_sigmoid(x)
        assert torch.isfinite(result).all()

    def test_batch(self):
        x = torch.tensor([0.1, 0.5, 0.9])
        result = inverse_sigmoid(x)
        assert result.shape == (3,)
        assert result[0] < 0
        assert abs(result[1].item()) < 1e-4
        assert result[2] > 0

    def test_sigmoid_roundtrip(self):
        x = torch.tensor([0.2, 0.5, 0.8])
        result = torch.sigmoid(inverse_sigmoid(x))
        assert torch.allclose(result, x, atol=1e-4)


class TestBiasInitWithProb:
    def test_default(self):
        result = bias_init_with_prob(0.01)
        expected = -math.log((1 - 0.01) / 0.01)
        assert abs(result - expected) < 1e-6

    def test_half_prob(self):
        result = bias_init_with_prob(0.5)
        assert abs(result - 0.0) < 1e-6

    def test_high_prob(self):
        result = bias_init_with_prob(0.99)
        expected = -math.log((1 - 0.99) / 0.99)
        assert abs(result - expected) < 1e-6


class TestGetActivation:
    def test_relu(self):
        act = get_activation('relu')
        assert isinstance(act, nn.ReLU)

    def test_silu(self):
        act = get_activation('silu')
        assert isinstance(act, nn.SiLU)

    def test_leaky_relu(self):
        act = get_activation('leaky_relu')
        assert isinstance(act, nn.LeakyReLU)

    def test_gelu(self):
        act = get_activation('gelu')
        assert isinstance(act, nn.GELU)

    def test_case_insensitive(self):
        act = get_activation('ReLU')
        assert isinstance(act, nn.ReLU)

    def test_invalid_raises(self):
        with pytest.raises(RuntimeError):
            get_activation('invalid_act')

    def test_relu_output(self):
        act = get_activation('relu')
        x = torch.tensor([-1.0, 0.0, 1.0])
        result = act(x)
        expected = torch.tensor([0.0, 0.0, 1.0])
        assert torch.allclose(result, expected)


class TestDeformableAttentionCoreFunc:
    def test_output_shape(self):
        bs, value_length, n_head, c = 2, 20, 4, 8
        n_points = 4
        Len_q = 10

        value = torch.randn(bs, value_length, n_head, c)
        value_spatial_shapes = [[4, 5]]
        sampling_locations = torch.rand(bs, Len_q, n_head, 1, n_points, 2)
        attention_weights = torch.softmax(
            torch.randn(bs, Len_q, n_head, 1, n_points), dim=-1
        )

        output = deformable_attention_core_func(
            value, value_spatial_shapes, sampling_locations, attention_weights
        )
        assert output.shape == (bs, Len_q, n_head * c)

    def test_output_finite(self):
        bs, n_head, c = 1, 2, 4
        h, w = 3, 4
        Len_q = 5
        n_points = 2

        value = torch.randn(bs, h * w, n_head, c)
        value_spatial_shapes = [[h, w]]
        sampling_locations = torch.rand(bs, Len_q, n_head, 1, n_points, 2)
        attention_weights = torch.softmax(
            torch.randn(bs, Len_q, n_head, 1, n_points), dim=-1
        )

        output = deformable_attention_core_func(
            value, value_spatial_shapes, sampling_locations, attention_weights
        )
        assert torch.isfinite(output).all()
