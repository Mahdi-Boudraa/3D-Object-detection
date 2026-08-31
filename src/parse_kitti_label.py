import torch
import numpy as np

def parse_kitti_label(label_path, target_class='Car',device = 'cuda'):
    '''
    Example usage:
    gt_boxes = parse_kitti_label('kitti/training/label_2/000008.txt', target_class='Car')
    print(gt_boxes.shape) # Output: (M, 7) -> [x, y, z, dx, dy, dz, yaw]
    '''
    gt_boxes = []
    
    with open(label_path, 'r') as f:
        lines = f.readlines()
        
    for line in lines:
        data = line.strip().split(' ')
        obj_type = data[0]
        
        if obj_type != target_class:
            continue
            
        # Parse 3D dimensions (h, w, l)
        h, w, l = float(data[8]), float(data[9]), float(data[10])
        
        # Parse 3D camera location (x, y, z)
        x_c, y_c, z_c = float(data[11]), float(data[12]), float(data[13])
        
        # Parse rotation around Y axis
        ry = float(data[14])
        
        # Convert Camera coordinates to LiDAR coordinates
        x_l = z_c
        y_l = -x_c
        z_l = -y_c + (h / 2.0)
        
        # Convert yaw angle from camera frame to LiDAR frame
        yaw_l = -ry - np.pi / 2.0
        # Normalize yaw to [-pi, pi]
        yaw_l = (yaw_l + np.pi) % (2 * np.pi) - np.pi
        
        gt_boxes.append([x_l, y_l, z_l, l, w, h, yaw_l])

    # this handels the case where there is no target class found
    if len(gt_boxes) == 0:
        print('no Cars in this data ...')
        return torch.zeros((0, 7), dtype=torch.float32,device=device)
        
    return torch.tensor(gt_boxes, dtype=torch.float32, device= device)

