import time

import torch.nn as nn
import torch.nn.functional as F
import torch
#-------------   upsample    --------------#
def pixelshuffle_block(in_channels,
                       out_channels,
                       upscale_factor=2,
                       kernel_size=3):
    conv = nn.Conv2d(in_channels,
                   out_channels * (upscale_factor ** 2),
                   kernel_size,
                   padding= int((kernel_size-1)/2))
    pixel_shuffle = nn.PixelShuffle(upscale_factor)
    return nn.Sequential(conv,pixel_shuffle)
#------------  特征提取       ----------------#
class ESA(nn.Module):
    def __init__(self,in_channels,esa_channels):
        super(ESA, self).__init__()
        self.conv1 = nn.Conv2d(in_channels,esa_channels,kernel_size=1)
        self.conv_f = nn.Conv2d(esa_channels,esa_channels,kernel_size=1)
        self.conv2 = nn.Conv2d(esa_channels,esa_channels,kernel_size=3,stride=2,padding=0)
        self.conv3 = nn.Conv2d(esa_channels,esa_channels,kernel_size=3,padding=1)
        self.conv4 = nn.Conv2d(esa_channels,in_channels,kernel_size=1)
        self.sigmoid =nn.Sigmoid()
    def forward(self,x):
        c1_ = self.conv1(x)   #in_channels _> esa_channels 残差连接
        c1 = self.conv2(c1_)  #步长为2
        max_pool = F.max_pool2d(c1,kernel_size=7, stride=3)
        c3 = self.conv3(max_pool)
        c3 = F.interpolate(c3,(x.size(2),x.size(3)),mode='bilinear',align_corners=False)
        cf = self.conv_f(c1_)
        c4 = self.conv4(c3+cf)
        m = self.sigmoid(c4)
        return x*m
class RLFB(nn.Module):
    def __init__(self,
                 in_channels,
                 mid_channels = None,
                 out_channels = None,
                 esa_channels = 16):
        super(RLFB,self).__init__()
        if mid_channels is None:
            mid_channels = in_channels
        if out_channels is None:
            out_channels = in_channels

        self.c1_r = nn.Conv2d(in_channels,mid_channels,kernel_size=3, padding=1)
        self.c2_r = nn.Conv2d(mid_channels,mid_channels,kernel_size=3, padding=1)
        self.c3_r = nn.Conv2d(mid_channels,in_channels,kernel_size=3, padding=1)

        self.c5 = nn.Conv2d(in_channels,out_channels,kernel_size=1)
        self.esa = ESA(out_channels,esa_channels)
        self.act = nn.LeakyReLU(negative_slope=0.05)

    def forward(self,x):
        out_1 = self.c1_r(x)
        out_1 = self.act(out_1)

        out_2 = self.c2_r(out_1)
        out_2 = self.act(out_2)

        out_3 = self.c3_r(out_2)
        out_3 = self.act(out_3)

        out = out_3 +x
        out = self.c5(out)

        out = self.esa(out)
        return out
class rlfn(nn.Module):
    def __init__(self,
                 in_channels=3,
                 out_channels=3,
                 feature_channels= 48,
                 mid_channels = 48,
                 upscale= 4):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels,feature_channels,kernel_size=3,padding=1)

        self.block_1 = RLFB(feature_channels, mid_channels)
        self.block_2 = RLFB(feature_channels, mid_channels)
        self.block_3 = RLFB(feature_channels, mid_channels)
        self.block_4 = RLFB(feature_channels, mid_channels)
        self.block_5 = RLFB(feature_channels, mid_channels)
        self.block_6 = RLFB(feature_channels, mid_channels)

        self.conv2 = nn.Conv2d(feature_channels,feature_channels,kernel_size=3,padding=1)
        self.upsampler = pixelshuffle_block(feature_channels,out_channels,upscale_factor=upscale)

    def forward(self,x):
        features = self.conv1(x)
        out_b1 = self.block_1(features)
        out_b2 = self.block_2(out_b1)
        out_b3 = self.block_3(out_b2)
        out_b4 = self.block_4(out_b3)
        out_b5 = self.block_5(out_b4)
        out_b6 = self.block_6(out_b5)

        out = self.conv2(out_b6)
        out = features + out

        out = self.upsampler(out)
        return out
if __name__ == "__main__":
    x = torch.rand(1,3,128,128)
    model = rlfn(in_channels=3,mid_channels=48,upscale=2)
    since = time.time()
    out = model(x)
    end = time.time()
    print("Calcute time:", end-since)
    print(out.shape)







