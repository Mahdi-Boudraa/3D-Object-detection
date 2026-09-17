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
from src.KITTI_test_dataset import KITTITestDataset

import os
import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from tqdm import tqdm

import os

def save_predictions_kitti_format(pred_boxes, scores, sample_id, output_dir="./predictions_kitti"):
    """
    Saves predictions in KITTI txt format.
    pred_boxes: numpy array (N, 7) [x, y, z, dx, dy, dz, yaw] in LiDAR frame
    scores: numpy array (N,) confidence scores
    """
    os.makedirs(output_dir, exist_ok=True)
    txt_path = os.path.join(output_dir, f"{sample_id}.txt")
    
    with open(txt_path, "w") as f:
        for box, score in zip(pred_boxes, scores):
            x_l, y_l, z_l, l, w, h, yaw_l = box
            
            # Convert LiDAR frame back to KITTI Camera Frame
            x_c = -y_l
            z_c = x_l
            y_c = -z_l + (h / 2.0)
            ry = -yaw_l - np.pi / 2.0
            ry = (ry + np.pi) % (2 * np.pi) - np.pi  # Normalize [-pi, pi]
            
            # Format: type truncated occluded alpha 2d_bbox(4) h w l x y z ry score
            line = f"Car -1 -1 -10 0.00 0.00 0.00 0.00 {h:.2f} {w:.2f} {l:.2f} {x_c:.2f} {y_c:.2f} {z_c:.2f} {ry:.2f} {score:.4f}\n"
            f.write(line)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Instantiate the network with identical parameters used during training[cite: 1]
    point_net = PointNet(in_features=9, out_features=64)
    pseudo_image = PseudoImage(in_channels=64, grid_x=432, grid_y=496)
    backbone = Backbone(in_channels=64, out_channels=[64, 128, 256], upsample_channels=128)
    head = DetectionHead(in_channels=384, num_anchors_per_cell=2, num_classes=1)

    point_pillar_model = PointPillars(point_net, pseudo_image, backbone, head).to(device)

    # 2. Load state dict[cite: 1]
    checkpoint_path = "point_pillar_model.pth"
    state_dict = torch.load(checkpoint_path, map_location=device)
    point_pillar_model.load_state_dict(state_dict)

    # 4. Load matching spatial anchors[cite: 1]

    anchor_generator = AnchorGenerator(
        x_range=[0.0, 69.12],
        y_range=[-39.68, 39.68],
        z_center=-1.78, 
        sizes=[1.6, 3.9, 1.56], 
        rotations=[0, 1.5707], 
        grid_shape=(496, 432),
        device=device
    ).generate_anchors()
    anchors = anchor_generator
    if not isinstance(anchors, torch.Tensor):
        anchors = torch.tensor(anchors, device=device)
    else:
        anchors = anchors.to(device)

    test_dataset = KITTITestDataset(data_dir="./data/training", num_samples=500)

    # 3. Freeze stats (disables batch normalization updates and dropout)
    point_pillar_model.eval()

    #here we trait the model and start predecting
    for bin_path, gt_boxes, sample_id in tqdm(test_dataset):

        # 1. Preprocess LiDAR data into pillars[cite: 1]
        point_2_pillars = PointCloudToPillars()
        pillars, coords = point_2_pillars(bin_path)

        pillars = pillars.to(device)
        coords = coords.to(device)

        # 2. Execute forward pass without computing gradients
        with torch.no_grad():
            pred_cls, pred_offsets, pred_direction = point_pillar_model(pillars, coords)

        # 3. Apply Sigmoid to classification logits to obtain confidence scores (0.0 to 1.0)[cite: 1, 3]
        pred_probs = torch.sigmoid(pred_cls)

        decoded_boxes, scores = decode_predictions(
            pred_cls=pred_cls, 
            pred_reg=pred_offsets, 
            pred_dir=pred_direction, 
            anchors=anchors, 
            score_thresh=0.3
        )

        # 3. Suppress Overlapping Duplicates
        pred_boxes = apply_bev_nms(decoded_boxes, scores, iou_threshold=0.1)

        save_predictions_kitti_format(pred_boxes,scores,sample_id)

        # 4. Render BEV
        # visualize_sample_bev_fast(
        #     bin_path=bin_path,
        #     gt_boxes=gt_boxes, # GT labels if available
        #     pred_boxes=pred_boxes
        # )
if __name__ == '__main__':
    main()