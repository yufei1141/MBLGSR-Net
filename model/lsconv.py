import torch
import torch.nn as nn
import torch.nn.functional as F
import copy

class LayerNorm2d(nn.Module):
    def __init__(self, dim, eps=1e-6):
        super().__init__()
        self.ln = nn.LayerNorm(dim, eps=eps)
    def forward(self, x):
        b, c, h, w = x.shape
        x = x.permute(0, 2, 3, 1).contiguous()
        x = self.ln(x)
        x = x.permute(0, 3, 1, 2).contiguous()
        return x

class ECA(nn.Module):
    def __init__(self, channels, k_size=3):
        super().__init__()
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.conv = nn.Conv1d(1, 1, kernel_size=k_size, padding=(k_size - 1) // 2, bias=False)
    def forward(self, x):
        # x: B,C,H,W -> B,1,C
        y = self.avg(x).squeeze(-1).permute(0, 2, 1)  # B,1,C
        y = self.conv(y)  # B,1,C
        y = y.permute(0, 2, 1).unsqueeze(-1)  # B,C,1,1
        return x * torch.sigmoid(y)


class SimpleGate(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, in_channels * 2, kernel_size=1, padding=0)
        self.conv2 = nn.Conv2d(in_channels, in_channels, kernel_size=1, padding=0)
    def forward(self, x):
        x = self.conv1(x)
        x1, x2 = x.chunk(2, dim=1)
        return self.conv2(x1 * x2)

class LSConv(nn.Module):
    def __init__(self, dim):
        super(LSConv, self).__init__()
        groups = dim // 4

        self.eca = ECA(dim)
        self.proj_in1 = nn.Conv2d(dim, dim, kernel_size=1, padding=0)
        self.proj_in2 = nn.Conv2d(dim, dim, kernel_size=1, padding=0)
        self.proj_out = nn.Conv2d(dim, dim, kernel_size=1, padding=0)

        self.conv1x1_1 = nn.Conv2d(dim//4, dim// 4, kernel_size=1, padding=0, groups=groups)
        self.conv1x1_2 = nn.Conv2d(dim// 4, dim// 4, kernel_size=3, padding=1, groups=groups)

        self.conv3x3_1 = nn.Conv2d(dim// 4, dim// 4, kernel_size=3, padding=1, groups=groups)
        self.conv3x3_2 = nn.Conv2d(dim// 4, dim// 4, kernel_size=5, padding=2, groups=groups)

        self.conv5x5_1 = nn.Conv2d(dim// 4, dim// 4, kernel_size=5, padding=2, groups=groups)
        self.conv5x5_2 = nn.Conv2d(dim// 4, dim// 4, kernel_size=7, padding=3, groups=groups)

        self.conv7x7_1 = nn.Conv2d(dim// 4, dim// 4, kernel_size=7, padding=3, groups=groups)
        self.conv7x7_2 = nn.Conv2d(dim// 4, dim// 4, kernel_size=9, padding=4, groups=groups)


        self.gate1_1 = nn.Conv2d(dim// 4, dim// 4, kernel_size=3, padding=2, dilation=2, groups=groups)
        self.gate2_1 = nn.Conv2d(dim// 4, dim// 4, kernel_size=5, padding=4, dilation=2, groups=groups)
        self.gate3_1 = nn.Conv2d(dim// 4, dim// 4, kernel_size=7, padding=6, dilation=2, groups=groups)
        self.gate4_1 = nn.Conv2d(dim// 4, dim// 4, kernel_size=9, padding=8, dilation=2, groups=groups)

        self.res_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, x):
        x1 = self.proj_in1(x)
        x2 = self.proj_in2(x)

        x1_1,x1_2,x1_3,x1_4= torch.chunk(x1,4,dim=1)

        s1 = torch.sigmoid(self.gate1_1(x1_1)) * self.conv1x1_2(x1_1) + (1 - torch.sigmoid(self.gate1_1(x1_1))) * self.conv1x1_1(x1_1)
        s2 = torch.sigmoid(self.gate2_1(x1_2)) * self.conv3x3_2(x1_2) + (1 - torch.sigmoid(self.gate2_1(x1_2))) * self.conv3x3_1(x1_2)
        s3 = torch.sigmoid(self.gate3_1(x1_3)) * self.conv5x5_2(x1_3) + (1 - torch.sigmoid(self.gate3_1(x1_3))) * self.conv5x5_1(x1_3)
        s4 = torch.sigmoid(self.gate4_1(x1_4)) * self.conv7x7_2(x1_4) + (1 - torch.sigmoid(self.gate4_1(x1_4))) * self.conv7x7_1(x1_4)


        out = torch.cat([s1, s2, s3, s4], dim=1)

        out = self.proj_out(self.eca(out) * F.silu(x2))
        return x + self.res_scale * out


class Block(nn.Module):
    def __init__(self, channels=48):
        super().__init__()
        self.channels = channels
        self.norm1 = LayerNorm2d(self.channels)
        self.atten = LSConv(self.channels)
        self.mlp = SimpleGate(self.channels)
        self.res_scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, inp):
        x = self.norm1(inp)
        x_1 = self.atten(x)  # atten already does residual scaling inside
        # apply small residual scaling around MLP
        x_2 = self.mlp(x_1)
        out = x_1 + self.res_scale * x_2
        # final residual
        return inp + self.res_scale * out

class ESA(nn.Module):
    def __init__(self, in_channels, esa_channels):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, esa_channels, kernel_size=1)
        self.conv_f = nn.Conv2d(esa_channels, esa_channels, kernel_size=1)
        self.conv2 = nn.Conv2d(esa_channels, esa_channels, kernel_size=3, stride=2, padding=1)
        self.conv3 = nn.Conv2d(esa_channels, esa_channels, kernel_size=3, padding=1)
        self.conv4 = nn.Conv2d(esa_channels, in_channels, kernel_size=1)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        c1_ = self.conv1(x)
        c1 = self.conv2(c1_)
        # use same padding compatible pooling
        max_pool = F.max_pool2d(c1, kernel_size=7, stride=3, padding=3)
        c3 = self.conv3(max_pool)
        c3 = F.interpolate(c3, size=(x.size(2), x.size(3)), mode='bilinear', align_corners=False)
        cf = self.conv_f(c1_)
        c4 = self.conv4(c3 + cf)
        m = self.sigmoid(c4)
        return x * m

class lsconv(nn.Module):
    def __init__(self, in_channels=3, out_channels=3, n_embed=60, num_blocks=25, scale_factor=2):
        super().__init__()
        self.patch_embed = nn.Conv2d(in_channels, n_embed, kernel_size=3, stride=1, padding=1)
        self.blocks = nn.ModuleList([Block(n_embed) for _ in range(num_blocks)])
        self.tail = ESA(n_embed, n_embed//2 if n_embed>=2 else n_embed)
        self.upshample = nn.Sequential(
            nn.Conv2d(n_embed, out_channels * (scale_factor ** 2), kernel_size=3, stride=1, padding=1, bias=False),
            nn.PixelShuffle(scale_factor)
        )

    def forward(self, in_img):
        inp_enc_level1 = self.patch_embed(in_img)
        x = inp_enc_level1
        for block in self.blocks:
            x = block(x)
        x = self.tail(x)
        out_to_shuffle = self.upshample(x + inp_enc_level1)
        return out_to_shuffle


if __name__ == "__main__":
    # quick sanity test: fusion before/after
    device = torch.device("cpu")
    net = lsconv(in_channels=3, out_channels=3, n_embed=48, num_blocks=4, scale_factor=2).to(device).eval()
    x = torch.randn(1, 3, 64, 64, device=device)
    with torch.no_grad():
        y1 = net(x)

    print("y shapes:", y1.shape)
