import numpy as np
import torch

class PointCloudToPillars(object):
    def __init__(self,
                 x_min=0.0, x_max=69.12, 
                 y_min=-39.68, y_max=39.68, 
                 z_min=-3.0, z_max=1.0,
                 vx=0.16, vy=0.16,
                 max_pillars=12000, 
                 max_points_per_pillar=100, device='cpu'):
        
        self.x_min, self.x_max = x_min, x_max
        self.y_min, self.y_max = y_min, y_max
        self.z_min, self.z_max = z_min, z_max
        self.vx, self.vy = vx, vy
        self.max_pillars = max_pillars
        self.max_points_per_pillar = max_points_per_pillar
        self.device = device

        self.grid_x = int((self.x_max - self.x_min) / self.vx)
        self.grid_y = int((self.y_max - self.y_min) / self.vy)

    def __call__(self, bin_path):
        # 1. Read binary file directly to tensor on device
        pts = np.fromfile(bin_path, dtype=np.float32).reshape(-1, 4)
        point_cloud = torch.from_numpy(pts).to(self.device)

        # 2. Filter spatial limits (ROI)
        mask = (point_cloud[:, 0] >= self.x_min) & (point_cloud[:, 0] < self.x_max) & \
               (point_cloud[:, 1] >= self.y_min) & (point_cloud[:, 1] < self.y_max) & \
               (point_cloud[:, 2] >= self.z_min) & (point_cloud[:, 2] < self.z_max)
        point_cloud = point_cloud[mask]

        if point_cloud.shape[0] == 0:
            return torch.zeros((0, self.max_points_per_pillar, 9), device=self.device), \
                   torch.zeros((0, 2), dtype=torch.long, device=self.device)

        # 3. Calculate 2D grid coordinates
        u = torch.floor((point_cloud[:, 0] - self.x_min) / self.vx).long()
        v = torch.floor((point_cloud[:, 1] - self.y_min) / self.vy).long()

        grid_keys = v * self.grid_x + u
        unique_keys, reversed_indices = torch.unique(grid_keys, return_inverse=True)

        num_pillars = min(len(unique_keys), self.max_pillars)
        
        # Keep only points belonging to the top 'max_pillars'
        valid_pillar_mask = reversed_indices < num_pillars
        point_cloud = point_cloud[valid_pillar_mask]
        reversed_indices = reversed_indices[valid_pillar_mask]
        u = u[valid_pillar_mask]
        v = v[valid_pillar_mask]

        # 4. Vectorized Point Selection Per Pillar (Truncate > max_points_per_pillar)
        # Sort points by pillar ID to group them contiguously
        sort_idx = torch.argsort(reversed_indices)
        reversed_indices = reversed_indices[sort_idx]
        point_cloud = point_cloud[sort_idx]
        u = u[sort_idx]
        v = v[sort_idx]

        # Get local point rank within each pillar
        # Computes 0, 1, 2... for points inside each pillar
        match_changes = torch.cat([
            torch.tensor([1], device=self.device),
            (reversed_indices[1:] != reversed_indices[:-1]).long()
        ])
        pillar_start_indices = torch.nonzero(match_changes).squeeze(1)
        
        # Generate point ranks within pillars
        point_ranks = torch.arange(len(point_cloud), device=self.device) - \
                      torch.repeat_interleave(pillar_start_indices, 
                                              torch.diff(torch.cat([pillar_start_indices, torch.tensor([len(point_cloud)], device=self.device)])))

        # Mask out points exceeding max_points_per_pillar
        pts_mask = point_ranks < self.max_points_per_pillar
        point_cloud = point_cloud[pts_mask]
        reversed_indices = reversed_indices[pts_mask]
        u = u[pts_mask]
        v = v[pts_mask]
        point_ranks = point_ranks[pts_mask]

        # 5. Vectorized Feature Augmentation (9D Features)
        # Feature a: raw point cloud (x, y, z, r)
        # Feature b: distance to mean (x - mean_x, y - mean_y, z - mean_z)
        mean_xyz = torch.zeros((num_pillars, 3), device=self.device)
        counts = torch.zeros((num_pillars, 1), device=self.device)
        
        mean_xyz.index_add_(0, reversed_indices, point_cloud[:, :3])
        counts.index_add_(0, reversed_indices, torch.ones((len(point_cloud), 1), device=self.device))
        mean_xyz = mean_xyz / counts.clamp(min=1.0)
        
        dist_to_mean = point_cloud[:, :3] - mean_xyz[reversed_indices]

        # Feature c: distance to pillar geometric center (x - center_x, y - center_y)
        x_center = self.x_min + (0.5 + u.float()) * self.vx
        y_center = self.y_min + (0.5 + v.float()) * self.vy
        dist_to_center_x = (point_cloud[:, 0] - x_center).unsqueeze(1)
        dist_to_center_y = (point_cloud[:, 1] - y_center).unsqueeze(1)

        # Concatenate into (total_valid_points, 9)
        features = torch.cat([
            point_cloud,
            dist_to_mean,
            dist_to_center_x,
            dist_to_center_y
        ], dim=1)

        # 6. Scatter 1D features directly into (num_pillars, max_points_per_pillar, 9)
        pillars = torch.zeros((num_pillars, self.max_points_per_pillar, 9), device=self.device)
        pillars[reversed_indices, point_ranks] = features

        # Extract coordinates per pillar (u, v)
        coors = torch.zeros((num_pillars, 2), dtype=torch.long, device=self.device)
        coors[reversed_indices] = torch.stack([u, v], dim=1)

        return pillars, coors