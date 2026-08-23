import torch.nn as nn
import torch

class bakcbone(nn.Module):
    def __init__(self,in_channels=64, out_channels = [64,128,256],upsample_channels=128,device = 'cuda'):
        super().__init__()

        self.block1 = nn.Sequential(
            nn.Conv2d(in_channels=in_channels,out_channels=out_channels[0],kernel_size=3,stride=1,padding=1,bias=False),
            nn.BatchNorm2d(out_channels[0]),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=out_channels[0],out_channels=out_channels[0],kernel_size = 3,stride=1, padding=1,bias= False),
            nn.BatchNorm2d(out_channels[0]),
            nn.ReLU(inplace=True)
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(in_channels=out_channels[0],out_channels=out_channels[1],kernel_size=3, stride=2,padding=1, bias=False),
            nn.BatchNorm2d(out_channels[1]),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=out_channels[1],out_channels= out_channels[1],kernel_size=3,stride=1,padding=1,bias=False),
            nn.BatchNorm2d(out_channels[1]),
            nn.ReLu(inplace=True)
        )

        self.block3 = nn.Sequential(
            nn.Conv2d(in_channels=out_channels[1],out_channels=out_channels[2],kernel_size=3, stride=2,padding=1,bias=False),
            nn.BatchNorm2d(out_channels[2]),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels = out_channels[2],out_channels = out_channels[2],kernel_size = 3, stride = 1, padding = 1, bias = False),
            nn.Batchnorm2d(out_channels[2]),
            nn.ReLu(inplace = True)
        )

        ## upsampling now

        self.deconv2 = nn.Sequential(
            nn.Conv2d(out_channels[0],upsample_channels,kernel_size=1, stride=1, bias=False),
            nn.BatchNorm2d(upsample_channels),
            nn.ReLU(inplace=True)
            
        )

        self.deconv2 = nn.Sequential(
            nn.ConvTranspose2d(out_channels[1],upsample_channels,kernel_size=2,stride=2,bias=False),
            nn.BatchNorm2d(upsample_channels),
            nn.ReLU(inplace=True)
        )

        self.deconv3 = nn.Sequential(
            nn.ConvTranspose2d(out_channels[2], upsample_channels,kernel_size=4, stride=4, bias=False),
            nn.BatchNorm2d(upsample_channels),
            nn.ReLU(inplace=True)
        )

        self.device = device


    def forward(self, x):
        '''
        applies downsampling and then upsampling for each pseudoImage to extract hidden features
        args:
            x: Pseudo Image of shape (B, C, H, W) eg.[1,64, 496,432]
        return:
            concatenated vector of three upsampled layers, shape((B, 384, H, W))
        '''
 
        
        x1 = self.block1(x)  # Shape: (B, 64, H, W)
        x2 = self.block2(x1) # Shape: (B, 128, H/2, W/2)
        x3 = self.block3(x2) # Shape: (B, 256, H/4, W/4)

        u1 = self.deconv1(x1) # Shape: (B, 128, H, W)
        u2 = self.deconv2(x2) # Shape: (B, 128, H, W)
        u3 = self.deconv3(x3) # Shape: (B, 128, H, W)

        # Concatenate along channel dimension
        out = torch.cat([u1, u2, u3], dim=1,).to(self.device) # Shape: (B, 384, H, W)
        return out