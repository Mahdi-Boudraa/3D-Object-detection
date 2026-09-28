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
from src.visualise_fn import *


bin_path = os.path.join("data","training","velodyne","000036.bin")
test_label_path = os.path.join("data","label","000036.txt")


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# 1. Instantiate the network with identical parameters used during training[cite: 1]
point_net = PointNet(in_features=9, out_features=64)
pseudo_image = PseudoImage(in_channels=64, grid_x=432, grid_y=496)
backbone = Backbone(in_channels=64, out_channels=[64, 128, 256], upsample_channels=128)
head = DetectionHead(in_channels=384, num_anchors_per_cell=2, num_classes=1)

point_pillar_model = PointPillars(point_net, pseudo_image, backbone, head).to(device)

# 2. Load state dict[cite: 1]
checkpoint_path = os.path.join("model","point_pillar_model.pth")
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
    score_thresh=0.35
)

# 3. Suppress Overlapping Duplicates
pred_boxes = apply_bev_nms(decoded_boxes, scores, iou_threshold=0.4)

gt_boxes = parse_kitti_gt_label(test_label_path, target_class='Car')

# 3. Suppress Overlapping Duplicates
final_pred_boxes = apply_bev_nms(decoded_boxes, scores, iou_threshold=0.1)

labels, matched_GT_indices = assign_anchor_labels(anchors, gt_boxes)

anchors_flat = anchors.reshape(-1, 7) # [428544, 7]

# 2. Get ground-truth offsets
test_gt_offsets = get_gt_offset(anchors_flat, gt_boxes, labels, matched_GT_indices)

visualize_sample_bev_fast(
    bin_path=bin_path,
    gt_boxes=gt_boxes,            # Green
    pred_boxes=final_pred_boxes # Red
)