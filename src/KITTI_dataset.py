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

        # Synchronize GPU before starting timer if using CUDA
        # if torch.cuda.is_available():
        #     torch.cuda.synchronize()
        # start_total = time.perf_counter()

        # # 1. Measure PointCloudToPillars
        # t0 = time.perf_counter()
        pillars, coords = self.point_2_pillars(bin_path)
        # if torch.cuda.is_available():
        #     torch.cuda.synchronize()
        # t_pillars = time.perf_counter() - t0

        # # 2. Measure parse_kitti_label
        # t0 = time.perf_counter()
        gt_boxes = parse_kitti_label(label_path, target_class='Car', device=self.device)
        # if torch.cuda.is_available():
        #     torch.cuda.synchronize()
        # t_label = time.perf_counter() - t0

        # # 3. Measure assign_anchor_labels
        # t0 = time.perf_counter()
        labels, matched_GT_indices = assign_anchor_labels(self.anchors, gt_boxes)
        # if torch.cuda.is_available():
        #     torch.cuda.synchronize()
        # t_assign = time.perf_counter() - t0

        # t_total = time.perf_counter() - start_total

        # # Print performance profiling summary for this sample
        # print(f"\n--- [Sample {sample_id}] __getitem__ Timing Breakdown ---")
        # print(f"1. PointCloudToPillars  : {t_pillars:.4f} sec ({(t_pillars / t_total) * 100:.1f}%)")
        # print(f"2. parse_kitti_label    : {t_label:.4f} sec ({(t_label / t_total) * 100:.1f}%)")
        # print(f"3. assign_anchor_labels : {t_assign:.4f} sec ({(t_assign / t_total) * 100:.1f}%)")
        # print(f"Total __getitem__ Time  : {t_total:.4f} sec")
        # print("-" * 50)

        return pillars, coords, gt_boxes, self.anchors, labels, matched_GT_indices