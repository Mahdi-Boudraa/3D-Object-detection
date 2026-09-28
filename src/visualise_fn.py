import torch
import numpy as np
from src.point_cloud_to_pillars import PointCloudToPillars
from src.point_net import PointNet
from src.pseudo_image import PseudoImage
from src.backbone import Backbone
from src.detection_head import DetectionHead
from src.point_pillars import PointPillars
from src.generate_anchors import AnchorGenerator  # Ensure your anchor generator is imported
from src.testing_fn import *
from src.assign_category_to_anchor import assign_anchor_labels
from src.get_gt_offset import get_gt_offset
import os
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from tqdm import tqdm
import torchvision

# --- 1. POST-PROCESSING: DECODE MODEL PREDICTIONS TO 3D BOXES ---
def decode_predictions(pred_cls, pred_reg, pred_dir, anchors, score_thresh=0.3):
    """
    Decodes raw model outputs into 3D bounding boxes [x, y, z, dx, dy, dz, yaw]
    and extracts their associated confidence scores.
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

    # 4. Decode spatial offsets (dx, dy, dz, dim_x, dim_y, dim_z)
    anchor_diagonal = torch.sqrt(anchors[:, 3]**2 + anchors[:, 4]**2)
    
    x = pred_reg[:, 0] * anchor_diagonal + anchors[:, 0]
    y = pred_reg[:, 1] * anchor_diagonal + anchors[:, 1]
    z = pred_reg[:, 2] * anchors[:, 5] + anchors[:, 2]
    
    dx = anchors[:, 3] * torch.exp(pred_reg[:, 3])
    dy = anchors[:, 4] * torch.exp(pred_reg[:, 4])
    dz = anchors[:, 5] * torch.exp(pred_reg[:, 5])
    
    # 5. Corrected Heading Angle Decoding
    # Clamp regressed sine prediction within [-1, 1] to prevent arcsin NaNs
    sin_delta = torch.clamp(pred_reg[:, 6], min=-1.0, max=1.0)
    delta_yaw = torch.arcsin(sin_delta)
    
    # Base decoded angle from anchor
    yaw = anchors[:, 6] + delta_yaw
    
    # Apply 180-degree bin offset from direction classification head
    dir_cls = torch.argmax(pred_dir, dim=-1)
    yaw = torch.where(dir_cls == 0, yaw, yaw + np.pi)
    
    # Normalize result to [-pi, pi]
    yaw = (yaw + np.pi) % (2 * np.pi) - np.pi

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
import numpy as np
import torch
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from typing import Optional, List, Union
from pathlib import Path

def visualize_sample_bev_fast(
    bin_path: Union[str, Path],
    gt_boxes: Optional[Union[np.ndarray, torch.Tensor]] = None,
    pred_boxes: Optional[Union[np.ndarray, torch.Tensor]] = None,
    x_range: List[float] = [0.0, 69.12],
    y_range: List[float] = [-39.68, 39.68],
    res: float = 0.1,
    lidar_cmap: str = 'bone',
    bg_color: str = '#121212',
    gt_color: str = '#00E5FF',  # Electric Cyan
    pred_color: str = '#FF9100' # Vibrant Orange
) -> None:
    """
    Renders a Bird's Eye View (BEV) of a LiDAR point cloud alongside 3D bounding boxes.
    
    Utilizes 2D rasterization for high-performance rendering compared to standard scatter plots.
    Properly aligns spatial coordinates and orientation vectors for KITTI-format datasets.

    Args:
        bin_path: Path to the raw binary LiDAR point cloud file.
        gt_boxes: Ground truth bounding boxes [x, y, z, dx, dy, dz, yaw].
        pred_boxes: Predicted bounding boxes [x, y, z, dx, dy, dz, yaw].
        x_range: Forward depth spatial cropping boundaries [min, max] in meters.
        y_range: Lateral spatial cropping boundaries [min, max] in meters.
        res: Grid cell resolution in meters per pixel.
        lidar_cmap: Matplotlib colormap for the elevation rendering.
        bg_color: Hex code for the canvas background.
        gt_color: Hex code for Ground Truth annotations.
        pred_color: Hex code for Prediction annotations.
    """
    bin_path = Path(bin_path)
    if not bin_path.exists():
        raise FileNotFoundError(f"LiDAR binary file not found: {bin_path}")

    # 1. Load and Crop LiDAR Points
    points = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)
    mask = (
        (points[:, 0] >= x_range[0]) & (points[:, 0] <= x_range[1]) &
        (points[:, 1] >= y_range[0]) & (points[:, 1] <= y_range[1])
    )
    points = points[mask]

    # 2. BEV Rasterization (Height-Map)
    grid_w = int(np.round((y_range[1] - y_range[0]) / res))
    grid_h = int(np.round((x_range[1] - x_range[0]) / res))

    x_img = np.clip(((points[:, 0] - x_range[0]) / res).astype(np.int32), 0, grid_h - 1)
    y_img = np.clip(((points[:, 1] - y_range[0]) / res).astype(np.int32), 0, grid_w - 1)

    bev_map = np.zeros((grid_h, grid_w), dtype=np.float32)
    sort_idx = np.argsort(points[:, 2])
    bev_map[x_img[sort_idx], y_img[sort_idx]] = points[sort_idx, 2]

    # 3. Canvas Setup
    fig, ax = plt.subplots(figsize=(10, 10))
    ax.set_facecolor(bg_color)
    
    # Transpose map (.T) to align X (rows) vertically and Y (cols) horizontally
    ax.imshow(
        bev_map.T, 
        cmap=lidar_cmap, 
        origin='lower',
        extent=[y_range[0], y_range[1], x_range[0], x_range[1]], 
        aspect='equal',
        alpha=0.85
    )

    # Helper: Convert Tensors to standardized Numpy matrices
    def format_boxes(boxes: Optional[Union[np.ndarray, torch.Tensor]]) -> np.ndarray:
        if boxes is None:
            return np.array([])
        if isinstance(boxes, torch.Tensor):
            boxes = boxes.detach().cpu().numpy()
        return np.atleast_2d(boxes)

    # Helper: Unified bounding box renderer
    def draw_boxes(boxes: np.ndarray, color: str, label: str) -> None:
        boxes = format_boxes(boxes)
        for box in boxes:
            if len(box) < 7:
                continue
            corners = get_bev_corners(box) 
            
            # Map coordinates to Matplotlib standard [Y_lateral, X_forward]
            plot_corners = corners[:, [1, 0]]
            polygon = patches.Polygon(
                plot_corners, closed=True, linewidth=2.0, 
                edgecolor=color, facecolor='none', label=label, alpha=0.9
            )
            ax.add_patch(polygon)
            
            # Render Direction Vector (Front Center Bumper)
            front_center_x = (corners[0, 0] + corners[1, 0]) / 2.0
            front_center_y = (corners[0, 1] + corners[1, 1]) / 2.0
            ax.plot([box[1], front_center_y], [box[0], front_center_x], color=color, linewidth=2.0, alpha=0.9)

    # 4. Render Annotations
    draw_boxes(gt_boxes, color=gt_color, label='Ground Truth')
    draw_boxes(pred_boxes, color=pred_color, label='Prediction')

    # 5. Plot Formatting
    ax.set_xlim(y_range[1], y_range[0])
    ax.set_ylim(x_range[0], x_range[1])
    ax.set_xlabel('Y: Lateral [meters]', color='#D3D3D3', fontsize=10)
    ax.set_ylabel('X: Forward [meters]', color='#D3D3D3', fontsize=10)
    ax.set_title("PointPillars BEV Perception Output", color='#FFFFFF', fontsize=14, pad=15)
    ax.tick_params(colors='#D3D3D3')

    # Deduplicate Legend
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    if by_label:
        legend = ax.legend(by_label.values(), by_label.keys(), loc='upper right', framealpha=0.9, facecolor=bg_color)
        for text in legend.get_texts():
            text.set_color('#FFFFFF')

    plt.tight_layout()
    plt.show()
def parse_kitti_gt_label(label_path, target_class='Car'):
    """
    Parses ground truth 3D boxes [x, y, z, dx, dy, dz, yaw] from KITTI label_2 folder.
    
    Returns:
        gt_boxes (torch.Tensor): Tensor of shape (M, 7) on CPU.
    """
    gt_boxes = []
    if not os.path.exists(label_path):
        return torch.empty((0, 7), dtype=torch.float32)
        
    with open(label_path, 'r') as f:
        for line in f.readlines():
            data = line.strip().split(' ')
            if data[0] != target_class:
                continue
            
            # 1. Dimensions (h, w, l) and Camera Location (x, y, z)
            h, w, l = float(data[8]), float(data[9]), float(data[10])
            x_c, y_c, z_c = float(data[11]), float(data[12]), float(data[13])
            ry = float(data[14])
            
            # 2. Convert Camera coordinates to LiDAR frame
            x_l = z_c
            y_l = -x_c
            z_l = -y_c + (h / 2.0)
            yaw_l = -ry - np.pi / 2.0
            yaw_l = (yaw_l + np.pi) % (2 * np.pi) - np.pi  # Normalize [-pi, pi]
            
            gt_boxes.append([x_l, y_l, z_l, l, w, h, yaw_l])
            
    if len(gt_boxes) == 0:
        return torch.empty((0, 7), dtype=torch.float32)
        
    # Always return a torch.Tensor, not a numpy array!
    return torch.tensor(gt_boxes, dtype=torch.float32)