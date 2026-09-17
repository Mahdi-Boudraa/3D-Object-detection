import numpy as np
import torch
import torchvision
import matplotlib.pyplot as plt
import matplotlib.patches as patches

# --- 1. POST-PROCESSING: DECODE MODEL PREDICTIONS TO 3D BOXES ---
def decode_predictions(pred_cls, pred_reg, pred_dir, anchors, score_thresh=0.3):
    """
    Decodes raw model outputs into 3D bounding boxes [x, y, z, dx, dy, dz, yaw]
    and extracts their associated confidence scores.
    
    Returns:
        decoded_boxes (torch.Tensor): Tensor of shape (N, 7) on CPU.
        cls_probs (torch.Tensor): Tensor of shape (N,) on CPU.
    """
    # 1. Flatten inputs safely
    pred_cls = pred_cls.reshape(-1)
    pred_reg = pred_reg.reshape(-1, 7)
    pred_dir = pred_dir.reshape(-1, 2)
    anchors = anchors.reshape(-1, 7).to(pred_reg.device)

    # 2. Sigmoid for binary class probabilities
    cls_probs = torch.sigmoid(pred_cls)
    
    # 3. Filter by confidence threshold
    mask = cls_probs > score_thresh
    if mask.sum() == 0:
        return torch.empty((0, 7), device="cpu"), torch.empty((0,), device="cpu")
        
    cls_probs = cls_probs[mask]
    pred_reg = pred_reg[mask]
    pred_dir = pred_dir[mask]
    anchors = anchors[mask]

    # 4. Decode offsets (dx, dy, dz, dim_x, dim_y, dim_z, dyaw)
    anchor_diagonal = torch.sqrt(anchors[:, 3]**2 + anchors[:, 4]**2)
    
    x = pred_reg[:, 0] * anchor_diagonal + anchors[:, 0]
    y = pred_reg[:, 1] * anchor_diagonal + anchors[:, 1]
    z = pred_reg[:, 2] * anchors[:, 5] + anchors[:, 2]
    
    dx = anchors[:, 3] * torch.exp(pred_reg[:, 3])
    dy = anchors[:, 4] * torch.exp(pred_reg[:, 4])
    dz = anchors[:, 5] * torch.exp(pred_reg[:, 5])
    
    # 5. Heading angle decoding
    dir_cls = torch.argmax(pred_dir, dim=-1)
    yaw = anchors[:, 6] + pred_reg[:, 6]
    yaw = torch.where(dir_cls == 0, yaw, yaw + np.pi)
    yaw = (yaw + np.pi) % (2 * np.pi) - np.pi # Normalize [-pi, pi]

    decoded_boxes = torch.stack([x, y, z, dx, dy, dz, yaw], dim=-1)
    
    return decoded_boxes.detach().cpu(), cls_probs.detach().cpu()


# --- 2. NON-MAXIMUM SUPPRESSION (BEV) ---
def apply_bev_nms(decoded_boxes, scores, iou_threshold=0.1):
    """
    Applies Non-Maximum Suppression (NMS) on Bird's Eye View (BEV) 2D bounding boxes.
    `decoded_boxes`: Tensor or NumPy array of shape (N, 7)
    `scores`: Tensor or NumPy array of shape (N,)
    """
    if len(decoded_boxes) == 0:
        return np.empty((0, 7))

    if isinstance(decoded_boxes, np.ndarray):
        boxes_tensor = torch.from_numpy(decoded_boxes)
        scores_tensor = torch.from_numpy(scores)
    else:
        boxes_tensor = decoded_boxes.cpu()
        scores_tensor = scores.cpu()

    # Convert 3D boxes [x, y, z, dx, dy, dz, yaw] into axis-aligned BEV [x1, y1, x2, y2]
    x = boxes_tensor[:, 0]
    y = boxes_tensor[:, 1]
    dx = boxes_tensor[:, 3]
    dy = boxes_tensor[:, 4]

    x1 = x - dx / 2.0
    y1 = y - dy / 2.0
    x2 = x + dx / 2.0
    y2 = y + dy / 2.0

    bev_boxes_2d = torch.stack([x1, y1, x2, y2], dim=1)

    # Apply PyTorch torchvision NMS
    keep_indices = torchvision.ops.nms(bev_boxes_2d, scores_tensor, iou_threshold)

    return boxes_tensor[keep_indices].numpy()


# --- 3. BEV CORNER CALCULATION ---
def get_bev_corners(box):
    """Calculates 4 BEV 2D corner coordinates for a box [x, y, z, dx, dy, dz, yaw]."""
    x, y, _, dx, dy, _, yaw = box
    
    # 2D local corners before rotation
    corners_local = np.array([
        [ dx / 2,  dy / 2],
        [ dx / 2, -dy / 2],
        [-dx / 2, -dy / 2],
        [-dx / 2,  dy / 2]
    ])
    
    # 2D Rotation Matrix
    rot_mat = np.array([
        [np.cos(yaw), -np.sin(yaw)],
        [np.sin(yaw),  np.cos(yaw)]
    ])
    
    # Rotate and translate to global LiDAR position
    corners_global = (rot_mat @ corners_local.T).T + np.array([x, y])
    return corners_global


# --- 4. FAST BEV VISUALIZATION FUNCTION ---
def visualize_sample_bev_fast(bin_path, gt_boxes=None, pred_boxes=None, 
                              x_range=[0, 69.12], y_range=[-39.68, 39.68], 
                              res=0.1):
    """
    Fast BEV Visualizer using 2D rasterization/imshow instead of slow point scattering.
    """
    # 1. Load LiDAR points
    points = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)
    
    # Crop points within ROI grid bounds
    mask = (points[:, 0] >= x_range[0]) & (points[:, 0] <= x_range[1]) & \
           (points[:, 1] >= y_range[0]) & (points[:, 1] <= y_range[1])
    points = points[mask]

    # 2. Rasterize point cloud into a fast 2D BEV Height-Map Image
    grid_w = int(np.round((y_range[1] - y_range[0]) / res))
    grid_h = int(np.round((x_range[1] - x_range[0]) / res))

    # Calculate discrete grid coordinates
    x_img = ((points[:, 0] - x_range[0]) / res).astype(np.int32)
    y_img = ((points[:, 1] - y_range[0]) / res).astype(np.int32)

    # Clip indices to safe bounds
    x_img = np.clip(x_img, 0, grid_h - 1)
    y_img = np.clip(y_img, 0, grid_w - 1)

    # Populate 2D canvas with max point height Z
    bev_map = np.zeros((grid_h, grid_w), dtype=np.float32)
    sort_idx = np.argsort(points[:, 2])
    bev_map[x_img[sort_idx], y_img[sort_idx]] = points[sort_idx, 2]

    # 3. Setup Fast Canvas Plotting
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.set_facecolor('black')

    # Fast raster plot
    ax.imshow(bev_map, cmap='viridis', origin='lower', 
              extent=[y_range[1], y_range[0], x_range[0], x_range[1]])

    # Convert Tensors to Numpy safely
    if isinstance(gt_boxes, torch.Tensor):
        gt_boxes = gt_boxes.detach().cpu().numpy()
    if isinstance(pred_boxes, torch.Tensor):
        pred_boxes = pred_boxes.detach().cpu().numpy()

    # 4. Draw Ground-Truth Bounding Boxes (Green)
    if gt_boxes is not None and len(gt_boxes) > 0:
        gt_boxes = np.atleast_2d(gt_boxes)
        for box in gt_boxes:
            if len(box) < 7:
                continue
            corners = get_bev_corners(box)
            polygon = patches.Polygon(corners[:, [1, 0]], closed=True, linewidth=1.8, 
                                      edgecolor='lime', facecolor='none', label='Ground Truth')
            ax.add_patch(polygon)
            
            front_center = (corners[0] + corners[1]) / 2.0
            ax.plot([box[1], front_center[1]], [box[0], front_center[0]], color='lime', linewidth=1.8)

    # 5. Draw Predicted Bounding Boxes (Red)
    if pred_boxes is not None and len(pred_boxes) > 0:
        pred_boxes = np.atleast_2d(pred_boxes)
        for box in pred_boxes:
            if len(box) < 7:
                continue
            corners = get_bev_corners(box)
            polygon = patches.Polygon(corners[:, [1, 0]], closed=True, linewidth=1.5, 
                                      edgecolor='red', facecolor='none', label='Prediction')
            ax.add_patch(polygon)
            
            front_center = (corners[0] + corners[1]) / 2.0
            ax.plot([box[1], front_center[1]], [box[0], front_center[0]], color='red', linewidth=1.5)

    # Plot formatting
    ax.set_xlim(y_range[1], y_range[0])
    ax.set_ylim(x_range[0], x_range[1])
    ax.set_xlabel('Y: Lateral [meters]', color='white')
    ax.set_ylabel('X: Forward [meters]', color='white')
    ax.set_title("PointPillars BEV Fast Visualization", color='white')

    # Legend deduplication
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    if by_label:
        ax.legend(by_label.values(), by_label.keys(), loc='upper right')

    plt.tight_layout()
    plt.show()