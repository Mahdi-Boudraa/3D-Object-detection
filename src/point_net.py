import torch.nn as nn
import torch

class PointNet(nn.Module):
    def __init__(self, in_features=9,out_features=64, device = 'cuda'):
        super().__init__()
        self.out_features = out_features

        self.linear = nn.Linear(in_features=in_features,out_features=out_features,bias=False,device=device)
        self.normalization = nn.BatchNorm1d(out_features,device=device)
        self.relu = nn.ReLU(inplace=True)
        self.device = device


    def forward(self, pillars):
        '''
        returns an (out_features) eg.64 feature for each pillar 
        - applies linea transformation then torch.max to choose biggest point as representant for each pillar
        return shape is: (P, out_features) eg. (8230, 64s)
        '''
        if pillars.ndim == 3:
            pillars = pillars.unsqueeze(0)
        b,p, n, c = pillars.shape
        x = pillars.reshape((-1,c))
        x = self.linear(x)
        x = self.normalization(x)
        x = self.relu(x)

        reshaped = x.reshape((p,n,-1)) # going back to original shape with c = 64

        pillar_embedding, _ = torch.max(reshaped,dim=1) # this results in shape (P, 64)

        return pillar_embedding.to(self.device)