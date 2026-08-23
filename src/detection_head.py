import torch.nn as nn
import torch

class DetectionHead(nn.Module):
    def __init__(self, in_channels = 384, num_anchors_per_cell = 2, num_classes = 1,device='cuda'):
        super().__init__()
        self.in_channels = in_channels
        self.num_anchors = num_anchors_per_cell
        self.num_classes = num_classes

        self.conv_cls = nn.Conv2d(in_channels=self.in_channels,out_channels=self.num_anchors * self.num_classes,kernel_size=1,stride=1,device=device) # this is classification head
        self.conv_box = nn.Conv2d(in_channels=self.in_channels, out_channels=self.num_anchors*7,kernel_size=1, stride=1,device=device) # returns offsets per box (location and dimensiions)
        self.conv_dir = nn.Conv2d(in_channels=self.in_channels, out_channels=self.num_anchors*2,kernel_size=1,stride=1,device=device) # for direction of logits (0 or 180/ 90 or 270)

        self.device = device

    def forward(self,x):
        '''
        structures the outputs predictions from backbone_neck as three heads:
                            ┌──► Conv2d(384, N_anchors * N_classes, kernel_size=1) ──► Classification Logits
                            │
        Input Feature Map ──┼──► Conv2d(384, N_anchors * 7, kernel_size=1)         ──► Bounding Box Offsets
        (B, 384, H, W)      │
                            └──► Conv2d(384, N_anchors * 2, kernel_size=1)         ──► Direction Logits

        output:
        logits: classification of the input into a class: (B,H,W,num_anchors_per_cell(2), numb_classes(1))
        offsets: detection box prediction: (B,H,W,anchors per cell, 7)
        direction: where is the box facing 0:north, 1 south, (B, H, W, Anchors per cell, 2)
        '''
        B,C,H,W = x.shape
        logits = self.conv_cls(x).permute(0,2,3,1).view(B,H,W,self.num_anchors,self.num_classes)
        offsets = self.conv_box(x).permute(0,2,3,1).view(B,H,W,self.num_anchors,-1)
        direction = self.conv_dir(x).permute(0,2,3,1).view(B,H,W,self.num_anchors,-1)

        return logits, offsets, direction
