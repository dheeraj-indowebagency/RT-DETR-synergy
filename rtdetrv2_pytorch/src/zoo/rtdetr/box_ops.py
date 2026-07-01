"""Re-exports box operations from shared utilities."""

from shared.box_ops import (
    box_cxcywh_to_xyxy,
    box_xyxy_to_cxcywh,
    box_iou,
    generalized_box_iou,
    masks_to_boxes,
)
