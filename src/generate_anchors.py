## 3D Anchor 
import torch.nn as nn
import torch

class AnchorGenerator:
    def __init__(self,x_range= [0.0, 69.12],y_range=[-39.68, 39.68],z_center=-1.78, sizes=[1.6, 3.9, 1.56], rotations=[0, 1.5707], grid_shape=(496, 432),device='cuda'):
        """
        x_range: [x_min, x_max] (e.g., [0.0, 69.12]) 
        y_range: [y_min, y_max](e.g., [-39.68, 39.68]) 
        z_center: float (e.g., -1.78) 
        sizes: list of anchor sizes [dx, dy, dz] (e.g., [1.6, 3.9, 1.56]) 
        rotations: list of angles in rad(e.g., [0, 1.5707]) 
        grid_shape: (H, W) of your feature map (e.g., (248, 216))
        """
        self.device = device
        self.x_range = torch.tensor(x_range,device=self.device)
        self.y_range = torch.tensor(y_range,device=self.device)
        self.z_center = torch.tensor(z_center,device=self.device)
        self.sizes = torch.tensor(sizes,device=self.device)
        self.rotations = torch.tensor(rotations,device=self.device)
        self.grid_h, self.grid_w = torch.tensor(grid_shape,device=self.device)


    def generate_anchors(self):
        '''
        we assign anchors to each point (center) of our grid of shape: grid_shape
        return
            (496, 432, 2, 7) for each anchor we have num_rotations eg.(2) * 7 features
            the 7 features are: (y,x, z_center,x_size,y_size, z_size, rotation)
        '''
        #here we find the step size (which is also the size of a grid cell) for x and y
        stride_x = (self.x_range[1]-self.x_range[0])/self.grid_w  #0.16m grid size for example
        stride_y = (self.y_range[1] - self.y_range[0])/self.grid_h

        num_rotations = len(self.rotations)

        # now we generate a point for each grid cell

        x_coord = torch.linspace(self.x_range[0] + stride_x/2, self.x_range[1] - stride_x/2, steps=self.grid_w,device=self.device) # steps here are number of point we want ( as big as out grid is)
        y_coord = torch.linspace(self.y_range[0] + stride_y/2, self.y_range[1] - stride_y/2, steps=self.grid_h,device=self.device)# we want to start and end at the center of first and last cell ( +- stride/2)


        # not sure about positions here, is it y,x or x,y 
        y, x = torch.meshgrid(y_coord,x_coord, indexing='ij')

        #we create a grid using out axes(x and y)
        grid = torch.stack((x,y), dim=-1).unsqueeze(2)

        grid = grid.repeat(1,1,num_rotations,1)  # we will be using repeat instead of expand -- we might change the anchor values later, with expand-->problems

        z_center = self.z_center.view(1,1,1,1).repeat(self.grid_h,self.grid_w,num_rotations,1).to(self.device)
        sizes = self.sizes.view(1,1,1,3).repeat(self.grid_h,self.grid_w,num_rotations,1).to(self.device)
        rotations = self.rotations.view(1,1,2,1).repeat(self.grid_h,self.grid_w,1,1).to(self.device)

        anchors = torch.cat([grid,z_center,sizes,rotations],dim=-1).to(self.device) 

        return anchors

        