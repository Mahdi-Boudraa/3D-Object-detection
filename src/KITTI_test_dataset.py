import os
from torch.utils.data import Dataset, DataLoader
import numpy as np
import torch


def parse_kitti_gt_label(label_path, target_class='Car'):
    """Parses ground truth 3D boxes [x, y, z, dx, dy, dz, yaw] from label_2 folder."""
    gt_boxes = []
    if not os.path.exists(label_path):
        return np.empty((0, 7))
        
    with open(label_path, 'r') as f:
        for line in f.readlines():
            data = line.strip().split(' ')
            if data[0] != target_class:
                continue
            
            # Dimensions (h, w, l) and Camera Location (x, y, z)
            h, w, l = float(data[8]), float(data[9]), float(data[10])
            x_c, y_c, z_c = float(data[11]), float(data[12]), float(data[13])
            ry = float(data[14])
            
            # Convert Camera coordinates to LiDAR frame
            x_l = z_c
            y_l = -x_c
            z_l = -y_c + (h / 2.0)
            yaw_l = -ry - np.pi / 2.0
            yaw_l = (yaw_l + np.pi) % (2 * np.pi) - np.pi  # Normalize [-pi, pi]
            
            gt_boxes.append([x_l, y_l, z_l, l, w, h, yaw_l])
            
    return np.array(gt_boxes) if len(gt_boxes) > 0 else np.empty((0, 7))

class KITTITestDataset(Dataset):
    def __init__(self, data_dir = './data/training', num_samples=1000):

        self.data_dir = data_dir
        self.velodyne_dir = os.path.join(data_dir, "velodyne")
        self.label_dir = os.path.join(data_dir, "label_2")
        
        # Get all frame IDs
        all_ids = sorted([f.split('.')[0] for f in os.listdir(self.velodyne_dir) if f.endswith('.bin')])
        
        # Select test sample indices
        self.sample_ids = all_ids[:num_samples]

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, idx):
        sample_id = self.sample_ids[idx]
        bin_path = os.path.join(self.velodyne_dir, f"{sample_id}.bin")
        label_path = os.path.join(self.label_dir, f"{sample_id}.txt")
        
        # Load Ground Truth 3D boxes
        gt_boxes = parse_kitti_gt_label(label_path, target_class='Car')
        
        return bin_path, gt_boxes, sample_id