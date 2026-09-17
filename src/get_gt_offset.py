import torch

def get_gt_offset(anchors, ground_truth, labels, matched_GT_indices):
    """
    Returns (x,y,z,w,l,h,yaw) encoded residual targets for ALL anchors.
    concept: calculates residuals only for positive anchors and scatters them
    into a tensor of zeros.

    Args:
        anchors: generated anchors tensor (N, 7) -> [x_a, y_a, z_a, dx_a, dy_a, dz_a, yaw_a]
        ground_truth: parsed Kitty labels (M, 7) -> [x_g, y_g, z_g, dx_g, dy_g, dz_g, yaw_g]
        labels: results from assign_anchor_label (N,) -> 1:Pos, 0:Neg, -1:Ignore
        matched_GT_indices: results from assign_anchor_label (N,) -> Index of GT matched to each anchor.
    Returns:
        targets_encoded: (N, 7) encoded residual offsets.
                         Contains residuals for positives (label==1), zero otherwise.
    """

    num_anchors = anchors.shape[0]
    targets_encoded = torch.zeros((num_anchors, 7), device=anchors.device)    # final output buffer (all anchors default to 0 )

    # 2. Define the positive mask (only compute residuals for label==1)
    pos_mask = (labels == 1)

    # If no positive anchors were found in this frame, return the zeros.
    if pos_mask.sum() == 0:
        return targets_encoded

    # 3. Apply mask to extract relevant data
    anchors_masked = anchors[pos_mask] # Shape: (Num_Pos, 7)
    matched_GT_indices_masked = matched_GT_indices[pos_mask] # Shape: (Num_Pos,)
    matched_GT_indices_masked = matched_GT_indices_masked.to(anchors.device)
    ground_truth = ground_truth.to(anchors.device) #############################
    ground_truth_masked = ground_truth[matched_GT_indices_masked] # Shape: (Num_Pos, 7)

    diag_base_a = torch.sqrt(anchors_masked[:, 3]**2 + anchors_masked[:, 4]**2)

    x_target = (ground_truth_masked[:, 0] - anchors_masked[:, 0]) / diag_base_a
    y_target = (ground_truth_masked[:, 1] - anchors_masked[:, 1]) / diag_base_a
    z_target = (ground_truth_masked[:, 2] - anchors_masked[:, 2]) / anchors_masked[:, 5]

    w_target = torch.log(ground_truth_masked[:, 3] / anchors_masked[:, 3])
    l_target = torch.log(ground_truth_masked[:, 4] / anchors_masked[:, 4])
    h_target = torch.log(ground_truth_masked[:, 5] / anchors_masked[:, 5])


    yaw_target = torch.sin(ground_truth_masked[:, 6] - anchors_masked[:, 6])


    # stack results along dimension 1 -> Shape (Num_Pos, 7)
    pos_encoded_targets = torch.stack(
        (x_target, y_target, z_target, w_target, l_target, h_target, yaw_target),dim=1)

    # Insert positive targets back into their original locations using the mask
    targets_encoded[pos_mask] = pos_encoded_targets

    return targets_encoded.to(anchors.device)