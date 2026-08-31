import torch
from torch.utils.data import Dataset
import os

from src.parse_kitti_label import parse_kitti_label
from src.point_cloud_to_pillars import PointCloudToPillars
from src.generate_anchors import AnchorGenerator
from src.assign_category_to_anchor import assign_anchor_labels
from src.get_gt_offset import get_gt_offset

class KITTIDataset(Dataset):
    def __init__(self, data_dir, mode='train', device = 'cuda'):
        '''
        give path to the data folder
        '''
        super().__init__()
        self.device = device
        self.data_dir = os.path.join(data_dir,'training','velodyne')
        self.label_dir = os.path.join(data_dir,'label')
        self.sample_ids = [f.split('.',)[0] for f in os.listdir(self.data_dir) if f.endswith('.bin')]

        self.point_2_pillars = PointCloudToPillars()
        anchor_generator = AnchorGenerator(x_range= [0.0, 69.12],y_range=[-39.68, 39.68],z_center=-1.78, 
                                                sizes=[1.6, 3.9, 1.56], rotations=[0, 1.5707], grid_shape=(496, 432),device=self.device)

        self.anchors = anchor_generator.generate_anchors()


    def __len__(self):
        return len(self.sample_ids)

    def __getitem__(self, index):
        sample_id = self.sample_ids[index]
        bin_path = os.path.join(self.data_dir,f'{sample_id}.bin')
        label_path = os.path.join(self.label_dir, f'{sample_id}.txt')

        pillars, coords = self.point_2_pillars(bin_path)

        gt_boxes = parse_kitti_label(label_path,target_class='Car',device=self.device)
        labels, matched_GT_indices = assign_anchor_labels(self.anchors,gt_boxes)
        


        return pillars,coords,gt_boxes, self.anchors,labels, matched_GT_indices

