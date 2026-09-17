import torch
import numpy as np

def assign_anchor_labels(anchors, ground_truth, positive_threshold=0.60, negative_threshold=0.45, device='cuda'):
    """
    Computes BEV IoU (including yaw) between N anchors and M ground truth boxes, 
    and assigns categorical labels and matched GT indices on GPU.
    """
    try:
        from mmcv.ops import box_iou_rotated
    except ImportError:
        raise ImportError("Please install mmcv-full to compute rotated IoU.")

    # 1. Reshape and explicitly push tensors to the requested device (GPU)
    # BEV layout expected by box_iou_rotated: [x_center, y_center, dx, dy, yaw]
    anchors_bev = anchors.reshape(-1, 7)[:, [0, 1, 3, 4, 6]].to(device)
    if isinstance(anchors, np.ndarray):
        anchors = torch.from_numpy(anchors)
    if isinstance(ground_truth, np.ndarray):
        ground_truth = torch.from_numpy(ground_truth)
    gt_boxes_bev = ground_truth.reshape(-1, 7)[:, [0, 1, 3, 4, 6]].to(device)

    num_anchors = anchors_bev.shape[0]

    # Handle empty ground truth frame
    if gt_boxes_bev.shape[0] == 0:
        labels = torch.zeros(num_anchors, dtype=torch.long, device=device)
        matched_gt_indices = torch.zeros(num_anchors, dtype=torch.long, device=device)
        return labels, matched_gt_indices

    # 2. Both inputs are guaranteed to be on 'device' (e.g., cuda:0)
    iou_matrix = box_iou_rotated(anchors_bev, gt_boxes_bev)  # Output shape: (N, M)

    # Default all anchors to Ignored (-1)
    labels = torch.full((num_anchors,), -1, dtype=torch.long, device=device)

    # Match 1: Find best match for each ANCHOR (N,)
    max_iou_per_anchor, matched_gt_indices = torch.max(iou_matrix, dim=1)

    labels[max_iou_per_anchor < negative_threshold] = 0
    labels[max_iou_per_anchor >= positive_threshold] = 1

    # Match 2: Enforce forcing rule (Best Anchor per GT)
    max_iou_per_gt, gt_argmax_anchors = torch.max(iou_matrix, dim=0)

    # Vectorized GPU target forcing (replaces slower Python loop)
    gt_indices = torch.arange(gt_boxes_bev.shape[0], device=device)
    labels[gt_argmax_anchors] = 1
    matched_gt_indices[gt_argmax_anchors] = gt_indices

    return labels, matched_gt_indices