import torch.nn as nn
import torch
import time
# channel attention
class CA_layer(nn.Module):
    def __init__(self,channel,reduction=16):
        super(CA_layer,self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        #feature channel downscale and unscale
        self.conv_du = nn.Sequential(
            nn.Conv2d(channel,channel//reduction,kernel_size=1,stride=1,padding=0,bias=True),
            nn.ReLU(inplace=True),
            nn.Conv2d(channel//reduction,channel,kernel_size=1,stride=1,padding=0,bias=True),
            nn.Sigmoid()
        )
    def forward(self,x):
        y = self.avg_pool(x)
        y = self.conv_du(y)  #check y
        return x*y
class RCAB(nn.Module):
    def __init__(self,reduction=16,n_feats = 64,bn = False,res_scale = 1):
        super(RCAB,self).__init__()
        models_body = []
        for i in range(2):
            models_body.append(nn.Conv2d(n_feats,n_feats,kernel_size =3,stride=1,padding=1,bias=True))
            if bn: models_body.append(nn.BatchNorm2d(n_feats))
            if i ==0: models_body.append(nn.ReLU(inplace=True))
        models_body.append(CA_layer(n_feats,reduction=reduction))
        self.body = nn.Sequential(*models_body)
        self.res_scale = res_scale

    def forward(self,x):
        res = self.body(x)
        res = res * self.res_scale + x
        return res
class ResidualGroup(nn.Module):
    def __init__(self,n_feats,n_resblocks = 20 ,bn = False):
        super(ResidualGroup,self).__init__()
        models_body = []
        models_body = [
            RCAB(n_feats = n_feats,bn=bn,res_scale=1,reduction=16) for i in range(n_resblocks)
        ]
        models_body.append(nn.Conv2d(n_feats,n_feats,kernel_size=3,stride=1,padding=1,bias=True))
        self.body = nn.Sequential(*models_body)

    def forward(self,x):
        res = self.body(x)
        res = res + x
        return res
class Upsampler(nn.Module):
    def __init__(self, n_feats,up_scale = 2 ):
        super(Upsampler,self).__init__()
        up_sequential = []
        if (up_scale & (up_scale-1)==0): # up_scale = 2^n
            up_sequential.append(nn.Conv2d(n_feats,4*n_feats,kernel_size=3,stride=1,padding=1,bias=True))
            up_sequential.append(nn.PixelShuffle(upscale_factor=up_scale))
        elif (up_scale ==3):
            up_sequential.append(nn.Conv2d(n_feats,9*n_feats,kernel_size=3,stride=1,padding=1,bias=True))
            up_sequential.append(nn.PixelShuffle(upscale_factor=up_scale))
        else:
            raise NotImplementedError
        self.up=nn.Sequential(*up_sequential)

    def forward(self,x):
        x = self.up(x)
        return x

class rcan(nn.Module):
    def __init__(self,in_channels,n_feats = 64,n_resgroups = 10,n_resblocks = 20,bn = False,up_scale = 2):
        super(rcan,self).__init__()
        models_head =[nn.Conv2d(in_channels,n_feats,kernel_size=3,stride=1,padding=1,bias=True)]

        models_body = [
            ResidualGroup(n_feats = n_feats,n_resblocks = n_resblocks,bn=bn) for i in range(n_resgroups)
        ]
        models_body.append(nn.Conv2d(n_feats,n_feats,kernel_size=3,stride=1,padding=1,bias=True))

        models_tail = [Upsampler(n_feats,up_scale),
                       nn.Conv2d(n_feats,3,kernel_size=3,stride=1,padding=1,bias=True)]
        self.models_head = nn.Sequential(*models_head)
        self.models_body = nn.Sequential(*models_body)
        self.models_tail = nn.Sequential(*models_tail)
    def forward(self,x):
        x = self.models_head(x)
        res = self.models_body(x)
        res = res + x
        out = self.models_tail(res)
        return out

if __name__ == '__main__':
    # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    device = 'cuda'
    print(device)
    x = torch.randn(1, 3, 128, 128).to(device).requires_grad_(True)
    model = RCAN()
    model = model.to(device)
    since = time.time()
    y = model(x)
    end = time.time();
    print(y.shape)
    print("time", time.time() - since)

    # 检查反向传播是否正确
    loss = y.mean()
    loss.backward()
    for name, param in model.named_parameters():
        if param.requires_grad:
            if param.grad is None:
                print(f'[Error] no grad for {name}')








