import numpy as np
import torch
import sys
import os

class PointCloudToPillars(object):
    def __init__(self,
                 x_min=0.0, x_max=69.12, 
                 y_min=-39.68, y_max=39.68, 
                 z_min=-3.0, z_max=1.0,
                 vx=0.16, vy=0.16,
                 max_pillars=12000, 
                 max_points_per_pillar=100,device='cuda'):
        
        self.x_min, self.x_max = x_min, x_max
        self.y_min, self.y_max = y_min, y_max
        self.z_min, self.z_max = z_min, z_max
        self.vx, self.vy = vx, vy
        self.max_pillars = max_pillars
        self.max_points_per_pillar = max_points_per_pillar
        self.device = device

        #how big our grid is, grid_x is maximum x index and grid_y max y index (number of rows/columns)
        self.grid_x = int((self.x_max - self.x_min) / self.vx)
        self.grid_y = int((self.y_max - self.y_min) / self.vy)   


    def __call__(self, bin_path):
        '''
        transforms the input bin into pillars, and assign to each pillar number of points
        return pillars(# of pillars, points inside each, features for each point) eg.[8235, 100, 9] / coors: x,y coordinates for each pillar
        args:
            bin_path: path to the training data

        '''
        point_cloud = torch.from_numpy(np.fromfile(bin_path,dtype=np.float32).reshape(-1,4)).to(self.device)
        mask = (point_cloud[:,0]>=self.x_min )& (point_cloud[:,0]<self.x_max) & \
                (point_cloud[:,1]>=self.y_min) &( point_cloud[:,1] <self.y_max) & \
                (point_cloud[:,2]>=self.z_min) & (point_cloud[:,2]<self.z_max) 

        point_cloud = point_cloud[mask]
        # u,v represent the indexes on the 2D grid where each x,y point falls (indices of pillars) --> go into coors
        u = torch.floor((point_cloud[:,0]-self.x_min)/self.vx).long() # rounding down to get integers
        v = torch.floor((point_cloud[:,1]-self.y_min)/self.vy ).long()# so all points with same u,v are grouped together

        # now we use a simple hashing function to map values with same indices to the same key (each key represent a pillar?)
        grid_keys = v * self.grid_x + u
        # now we get the pillars (unique keys) and a mapping of each row (point) to the pillar it belongs to (index of reversed_indices)
        unique_keys, reversed_indices = torch.unique(grid_keys,return_inverse=True)

        num_pillars = min(len(unique_keys), self.max_pillars)
        unique_keys = unique_keys[:num_pillars]

        # print(f'num pillars:{num_pillars}, unique keys: {unique_keys.shape}')

        #initialize output vectors
        pillars = torch.zeros((num_pillars,self.max_points_per_pillar,9),device = self.device)
        #coors are the indices of the non empty pillars - position in the bird's eye view grid
        coors = torch.zeros((num_pillars,2),dtype=torch.long, device=self.device)

        for i in range (num_pillars):
            mask = ( reversed_indices == i)
            masked_points = point_cloud[mask]
            # print(masked_points.shape)

            if masked_points.shape[0] > self.max_points_per_pillar:
                masked_points = masked_points[:self.max_points_per_pillar]

            num_pts = masked_points.shape[0]
            # this is the indexes of a 2d bird's view of points inside a pillar / can cover multiple indices (size = 0.16m)
            u_idx = u[mask][:num_pts]
            v_idx = v[mask][:num_pts]

            xyz_mean = torch.mean(masked_points[:,:3],dim=0) #dim=0 correspond to columns
            distance_to_mean = masked_points[:,:3] - xyz_mean  # distance to the meand of all points(relative to the points)

            x_pillar_center = self.x_min +(0.5 + u_idx.float())*self.vx
            y_pillar_center = self.y_min + (0.5 + v_idx.float())*self.vy

            distance_to_center_x = masked_points[:,0] - x_pillar_center # distance of each point to the center of the pillar
            distance_to_center_y = masked_points[:,1] - y_pillar_center
            #returned shape 
            pillar = torch.cat((
                masked_points,
                distance_to_mean,
                distance_to_center_x.unsqueeze(1),
                distance_to_center_y.unsqueeze(1)),
                dim = 1)

            pillars[i,:num_pts,:] = pillar
            coors[i] = torch.tensor([u_idx[0],v_idx[0]],device=self.device)



        return pillars, coors  ## pillars: (# of pillars, points inside each, features for each point),, coors: x,y coordinates for each pillar

