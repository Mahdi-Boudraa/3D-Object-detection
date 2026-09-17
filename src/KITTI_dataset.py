import torch
from torch.utils.data import Dataset
import os
import time

from src.parse_kitti_label import parse_kitti_label
from src.point_cloud_to_pillars import PointCloudToPillars
from src.generate_anchors import AnchorGenerator
from src.assign_category_to_anchor import assign_anchor_labels
from src.get_gt_offset import get_gt_offset

# class KITTIDataset(Dataset):
#     def __init__(self,anchors, data_dir, mode='train', device = 'cpu'):
#         '''
#         give path to the data folder
#         '''
#         super().__init__()
#         self.device = device
#         self.data_dir = os.path.join(data_dir,'training','velodyne')
#         self.label_dir = os.path.join(data_dir,'label')
#         self.sample_ids = [f.split('.',)[0] for f in os.listdir(self.data_dir) if f.endswith('.bin')]

#         self.point_2_pillars = PointCloudToPillars()
       
#         self.anchors = anchors


#     def __len__(self):
#         return len(self.sample_ids)

#     def __getitem__(self, index):
#         sample_id = self.sample_ids[index]
#         bin_path = os.path.join(self.data_dir,f'{sample_id}.bin')
#         label_path = os.path.join(self.label_dir, f'{sample_id}.txt')

#         pillars, coords = self.point_2_pillars(bin_path)

#         gt_boxes = parse_kitti_label(label_path,target_class='Car',device=self.device)
#         labels, matched_GT_indices = assign_anchor_labels(self.anchors,gt_boxes)
        


#         return pillars,coords,gt_boxes, self.anchors,labels, matched_GT_indices

class KITTIDataset(Dataset):
    def __init__(self, anchors, data_dir, mode='train', device='cpu'):
        super().__init__()
        self.device = device
        self.data_dir = os.path.join(data_dir, 'training', 'velodyne')
        self.label_dir = os.path.join(data_dir, 'label')
        self.sample_ids = [f.split('.')[0] for f in os.listdir(self.data_dir) if f.endswith('.bin')]

        self.point_2_pillars = PointCloudToPillars()
        self.anchors = anchors

    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, index):
        sample_id = self.sample_ids[index]
        bin_path = os.path.join(self.data_dir, f'{sample_id}.bin')
        label_path = os.path.join(self.label_dir, f'{sample_id}.txt')


        pillars, coords = self.point_2_pillars(bin_path)

        gt_boxes = parse_kitti_label(label_path, target_class='Car', device=self.device)

        labels, matched_GT_indices = assign_anchor_labels(self.anchors, gt_boxes)

        return pillars, coords, gt_boxes, self.anchors, labels, matched_GT_indices