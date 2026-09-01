import torch.nn as nn
import torch

class PseudoImage(nn.Module):
    def __init__(self, in_channels = 64 ,grid_x=432, grid_y=496,device='cuda'):
        super().__init__()

        self.in_channels = in_channels
        self.grid_x = grid_x
        self.grid_y = grid_y
        self.device = device

    def forward(self,pillars,coors):
        '''
        creates a grid of sizes(grix_x,grid_y) for each bin and assigns pillar features to each grid point (64 feature)
        args:
            pillars: embedded pillars: output of PointNet of shape eg.(8235, 64)
            coors: output of PoinCloudToPillars: coordinations of each pillr (8235,2) x,y
        return:
            image of shape (batches:1, channels:64, Height:496, Width:432)
        '''

        # num_pillars = pillars.shape[0]

        pseudo_image = torch.zeros((self.in_channels,self.grid_y,self.grid_x),device=self.device)



        x_idx = coors[...,0].reshape(-1)
        y_idx = coors[...,1].reshape(-1)

        
        pseudo_image[:,y_idx,x_idx] = pillars.t()  # for each point of the grid 432*496 we have 64 features from the pillar in that point

        return pseudo_image.unsqueeze(0)

