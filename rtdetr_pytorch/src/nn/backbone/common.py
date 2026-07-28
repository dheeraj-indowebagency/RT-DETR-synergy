"""Re-exports shared NN utilities for backward compatibility."""

from shared.nn_utils import (
    ConvNormLayer,
    FrozenBatchNorm2d,
    freeze_batch_norm2d,
    get_activation,
    IntermediateLayerGetter,
)
