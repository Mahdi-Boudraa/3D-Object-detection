import torch
from torch.utils.data import DataLoader

from KITTI_dataset import KITTIDataset
from point_net import PointNet
from pseudo_image import PseudoImage
from backbone import Backbone
from detection_head import DetectionHead
from point_pillars import PointPillars
from total_loss import TotalLoss



def main():

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # test_path = '..\\data\\training\\velodyne\\000000.bin'
    # point_2_pillars = PointCloudToPillars()
    # pillars, coords = point_2_pillars(test_path)

    train_dataset = KITTIDataset(data_dir='..\\data',mode='train')
    train_loader = DataLoader(dataset=train_dataset,
                              batch_size=1,
                              shuffle=True)

    # we transform pillars to 64 channels, to get more information
    point_net = PointNet(in_features=9,out_features=64)
    #transform pillars into 2d (bird's eye view)
    pseudo_image = PseudoImage(in_channels=64,grid_x=432, grid_y=496)
    # we need backbone initialization
    backbone = Backbone(in_channels=64, out_channels = [64,128,256],upsample_channels=128)
    # now we get the detection head
    head = DetectionHead(in_channels = 384, num_anchors_per_cell = 2, num_classes = 1)

    # we build the point pillar network for predictions
    point_pillar_model = PointPillars(point_net,pseudo_image,backbone,head)
    point_pillar_model = point_pillar_model.to(device)


    total_loss_fn = TotalLoss(class_weight = 0.1, offset_weights = 0.2, direction_weights=0.2)

    optimizer = torch.optim.AdamW(point_pillar_model.parameters(), lr=0.003, weight_decay=0.01)


    point_pillar_model.train()

    optimizer.zero_grad()

    pred_class, pred_offsets, pred_direction = point_pillar_model.forward(pillars,coords)
    print(pred_class.shape, pred_offsets.shape, pred_direction.shape)


if __name__ == '__main__':
    main()