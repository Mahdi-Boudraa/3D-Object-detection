## This code was AI generated, because i could not implement IoU with consideration of the angles :/ so i had to use mmcv
## this is run independently of the backbone and predictions (can be run with dataloader)
# Standard driving detection kernel library (MMCV)
import mmcv
import torch


def assign_anchor_labels(anchors, ground_truth, positive_threshold=0.60, negative_threshold=0.45):
    """
    Computes BEV IoU (including yaw) between N anchors and M ground truth boxes, 
    and assigns categorical labels and matched GT indices.
    Label anchors as Positive (IoU >= 0.6), Negative (IoU < 0.45), or Ignored (in between).
    args:
        anchors: generated anchors in the grid(H, W, rotations, features) eg; torch.Size([496, 432, 2, 7])
        ground_truth: actual anchors from the training dataset (M, 7) -> [x, y, z, dx, dy, dz, yaw]
    output:
        labels: tells if an anchor is part of ground truth or not: 1 or 0, -1 for ignored anchors, (428544)
        matched_gt_indices: has the index of the best matching ground truth (1/0) if only 2 gt (428544)

    """
    try:
        from mmcv.ops import box_iou_rotated
    except ImportError:
        raise ImportError("Please install mmcv-full to compute rotated IoU. "
                        "e.g., pip install mmcv-full -f https://download.openmmlab.com/mmcv/dist/cu111/torch1.8.0/index.html")

    
    # Anchors shape was torch.Size([496, 432, 2, 7]) -> reshape to (N, 7)
    anchors_bev = anchors.reshape(-1,7)[:, [0,1,3,4,6]].to(anchors.device)
    
    # Assuming ground_truth is (M, 7), extracting only BEV parameters
    gt_boxes_bev = ground_truth.reshape(-1,7)[:, [0,1,3,4,6]].to(anchors.device)

    # we handle the case where we could not find any target class in training data
    if gt_boxes_bev.shape[0] == 0:
        labels = torch.zeros((anchors_bev.shape[0],), dtype= torch.long, device= anchors.device)
        matched_gt_indices = torch.zeros((anchors_bev.shape[0],), dtype=torch.long, device=anchors.device)
        return labels, matched_gt_indices

    # CHANGE: Utilize an oriented CUDA kernel rather than axis-aligned torch.max/min math.
    # Input: (N, 5) and (M, 5)
    # Output: (N, M) matrix of intersection scores, handles any yaw rotation.

    iou_matrix = box_iou_rotated(anchors_bev, gt_boxes_bev) # Output shape (N, M)

    num_anchors = iou_matrix.shape[0]
    
    # Default all anchors to Ignored (-1)
    labels = torch.full((num_anchors,), -1, dtype=torch.long, device=anchors.device)
    
    # Match 1: Find best match for each ANCHOR (N,)
    max_iou_per_anchor, matched_gt_indices = torch.max(iou_matrix, dim=1) # when an anchors is part of a multiple truth boxes, choose best match
                                                                          # return best match IoU and its index (0 or 1) if only 2 GTruths 

    labels[max_iou_per_anchor < negative_threshold] = 0 # if best match is not good enough don't count it
    
    # Rule B: Assign Positives (Category +1)
    labels[max_iou_per_anchor >= positive_threshold] = 1 # only consider high probable matches; >=0.6 IoU
    
    # Match 2: Enforce forcing rule. Find max match for each Ground Truth (M,)
    max_iou_per_gt, gt_argmax_anchors = torch.max(iou_matrix, dim=0) # returns max and index of best matching anchor for each gound truth
    
    # Force the best-overlapping anchors positive
    for gt_idx, anchor_idx in enumerate(gt_argmax_anchors):
        labels[anchor_idx] = 1
        matched_gt_indices[anchor_idx] = gt_idx
        
    return labels, matched_gt_indices