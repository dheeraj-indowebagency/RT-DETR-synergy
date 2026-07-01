import torch
import torch.nn as nn
import math
import pytest

from conftest import load_module

utils = load_module('v2_rtdetr_utils', 'src/zoo/rtdetr/utils.py')

inverse_sigmoid = utils.inverse_sigmoid
bias_init_with_prob = utils.bias_init_with_prob
get_activation = utils.get_activation
deformable_attention_core_func = utils.deformable_attention_core_func
deformable_attention_core_func_v2 = utils.deformable_attention_core_func_v2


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

    def test_clipping(self):
        x = torch.tensor([-0.5, 1.5])
        result = inverse_sigmoid(x)
        assert torch.isfinite(result).all()

    def test_sigmoid_roundtrip(self):
        x = torch.tensor([0.2, 0.5, 0.8])
        result = torch.sigmoid(inverse_sigmoid(x))
        assert torch.allclose(result, x, atol=1e-4)

    def test_batch(self):
        x = torch.rand(10)
        result = inverse_sigmoid(x)
        assert result.shape == (10,)
        assert torch.isfinite(result).all()


class TestBiasInitWithProb:
    def test_default(self):
        result = bias_init_with_prob(0.01)
        expected = -math.log((1 - 0.01) / 0.01)
        assert abs(result - expected) < 1e-6

    def test_half(self):
        result = bias_init_with_prob(0.5)
        assert abs(result) < 1e-6

    def test_high_prob(self):
        result = bias_init_with_prob(0.99)
        assert result > 0


class TestGetActivation:
    def test_relu(self):
        act = get_activation('relu')
        assert isinstance(act, nn.ReLU)

    def test_silu(self):
        act = get_activation('silu')
        assert isinstance(act, nn.SiLU)

    def test_swish(self):
        act = get_activation('swish')
        assert isinstance(act, nn.SiLU)

    def test_gelu(self):
        act = get_activation('gelu')
        assert isinstance(act, nn.GELU)

    def test_leaky_relu(self):
        act = get_activation('leaky_relu')
        assert isinstance(act, nn.LeakyReLU)

    def test_hardsigmoid(self):
        act = get_activation('hardsigmoid')
        assert isinstance(act, nn.Hardsigmoid)

    def test_none(self):
        act = get_activation(None)
        assert isinstance(act, nn.Identity)

    def test_module_passthrough(self):
        m = nn.Tanh()
        act = get_activation(m)
        assert act is m

    def test_invalid_raises(self):
        with pytest.raises(RuntimeError):
            get_activation('invalid')

    def test_case_insensitive(self):
        act = get_activation('ReLU')
        assert isinstance(act, nn.ReLU)

    def test_inplace(self):
        act = get_activation('relu', inpace=True)
        assert act.inplace is True


class TestDeformableAttentionCoreFunc:
    def test_output_shape(self):
        bs, n_head, c = 2, 4, 8
        h, w = 4, 5
        n_points = 4
        Len_q = 10

        value = torch.randn(bs, h * w, n_head, c)
        value_spatial_shapes = [[h, w]]
        sampling_locations = torch.rand(bs, Len_q, n_head, 1, n_points, 2)
        attention_weights = torch.softmax(
            torch.randn(bs, Len_q, n_head, 1, n_points), dim=-1
        )

        output = deformable_attention_core_func(
            value, value_spatial_shapes, sampling_locations, attention_weights
        )
        assert output.shape == (bs, Len_q, n_head * c)
        assert torch.isfinite(output).all()


class TestDeformableAttentionCoreFuncV2:
    def test_output_shape_default(self):
        bs, n_head, c = 2, 4, 8
        h, w = 4, 5
        n_points = 4
        Len_q = 10

        value = torch.randn(bs, h * w, n_head, c)
        value_spatial_shapes = [[h, w]]
        sampling_locations = torch.rand(bs, Len_q, n_head, n_points, 2)
        attention_weights = torch.softmax(
            torch.randn(bs, Len_q, n_head, n_points), dim=-1
        )

        output = deformable_attention_core_func_v2(
            value, value_spatial_shapes, sampling_locations,
            attention_weights, num_points_list=[n_points], method='default'
        )
        assert output.shape == (bs, Len_q, n_head * c)
        assert torch.isfinite(output).all()

    def test_output_shape_discrete(self):
        bs, n_head, c = 1, 2, 4
        h, w = 3, 4
        n_points = 2
        Len_q = 5

        value = torch.randn(bs, h * w, n_head, c)
        value_spatial_shapes = [[h, w]]
        sampling_locations = torch.rand(bs, Len_q, n_head, n_points, 2)
        attention_weights = torch.softmax(
            torch.randn(bs, Len_q, n_head, n_points), dim=-1
        )

        output = deformable_attention_core_func_v2(
            value, value_spatial_shapes, sampling_locations,
            attention_weights, num_points_list=[n_points], method='discrete'
        )
        assert output.shape == (bs, Len_q, n_head * c)
        assert torch.isfinite(output).all()
