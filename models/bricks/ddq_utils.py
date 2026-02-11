import torch
from torchvision.ops import batched_nms
from typing import List
from torch import Tensor

def bbox_cxcywh_to_xyxy(bbox: Tensor) -> Tensor:
    cx, cy, w, h = bbox.split((1, 1, 1, 1), dim=-1)
    bbox_new = [(cx - 0.5 * w), (cy - 0.5 * h), (cx + 0.5 * w), (cy + 0.5 * h)]
    return torch.cat(bbox_new, dim=-1)


def distinct_nms(
    proposals: Tensor,
    scores: Tensor,
    iou_threshold: float,
    max_detections: int = None,
) -> List[Tensor]:
    batch_size, num_queries, _ = proposals.shape
    keep_indices = []
    for b in range(batch_size):
        boxes_xyxy = bbox_cxcywh_to_xyxy(proposals[b])  # (N, 4)
        scores_per_img = scores[b]  # (N,)
        class_idxs = torch.zeros_like(scores_per_img, dtype=torch.int64)
        keep = batched_nms(boxes_xyxy, scores_per_img, class_idxs, iou_threshold)
        if max_detections is not None:
            keep = keep[:max_detections]
        keep_indices.append(keep)
    return keep_indices
