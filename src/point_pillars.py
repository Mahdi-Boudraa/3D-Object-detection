import torch
import torch.nn as nn


class PointPillars(nn.Module):
    def __init__(self,point_net, pseudo_image, backbone, head):
        super().__init__()
        self.point_net = point_net
        self.pseudo_image = pseudo_image
        self.backbone = backbone
        self.head= head

    def forward (self, pillars,coords):

        embedded_pillars = self.point_net.forward(pillars)
        bev_img = self.pseudo_image.forward(embedded_pillars,coords)

        out_backbone = self.backbone.forward(bev_img)

        logits, offsets, direction = self.head.forward(out_backbone)

        return logits, offsets, direction

