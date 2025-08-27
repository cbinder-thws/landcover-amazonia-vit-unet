# models/unet_branch.py

import torch
import torch.nn as nn
import torch.nn.functional as F

# Double convolution block for UNet
class DoubleConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.double_conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.double_conv(x)

# Downsampling block for UNet
class Down(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            nn.MaxPool2d(2),
            DoubleConv(in_channels, out_channels)
        )

    def forward(self, x):
        return self.block(x)

# Upsampling block for UNet
class Up(nn.Module):
    def __init__(self, in_channels, out_channels, bilinear=True):
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)
        else:
            self.up = nn.ConvTranspose2d(in_channels // 2, in_channels // 2, kernel_size=2, stride=2)
        self.conv = DoubleConv(in_channels, out_channels)

    def forward(self, x1, x2):
        x1 = self.up(x1)
        diffY = x2.size(2) - x1.size(2)
        diffX = x2.size(3) - x1.size(3)
        x1 = F.pad(x1, [diffX // 2, diffX - diffX // 2,
                        diffY // 2, diffY - diffY // 2])
        return self.conv(torch.cat([x2, x1], dim=1))

# Output convolution block for UNet
class OutConv(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1)

    def forward(self, x):
        return self.conv(x)

# UNet branch
class UNetBranch(nn.Module):
    def __init__(self, in_channels=10, n_classes=15, out_channels=768, bilinear=True):
        super().__init__()
        # Initialize the UNet architecture
        self.inc = DoubleConv(in_channels, 64)
        
        # Downsampling path
        self.down1 = Down(64, 128) # 64 -> 128
        self.down2 = Down(128, 256) # 128 -> 256
        self.down3 = Down(256, 512) # 256 -> 512         
        self.down4 = Down(512, 1024) 
    
        factor = 2 if bilinear else 1

        # Upsampling path
        self.up1 = Up(1536, 512 // factor, bilinear)  # 1024 -> 512
        self.up2 = Up(512, 256 // factor, bilinear)   # 256 -> 256
        self.up3 = Up(256, 128 // factor, bilinear)   # 128 -> 128
        self.up4 = Up(128, 64, bilinear)              # 64 -> 64

        # Output convolution
        self.project = nn.Conv2d(256 // factor, out_channels, kernel_size=1) # 256 -> out_channels
        self.adaptive_pool = nn.AdaptiveAvgPool2d((14, 14)) # 14x14

    def forward(self, x):
        # Encoder
        x1 = self.inc(x)        # [B, 64, 224, 224]
        x2 = self.down1(x1)     # [B, 128, 112, 112]
        x3 = self.down2(x2)     # [B, 256, 56, 56]
        x4 = self.down3(x3)     # [B, 512, 28, 28]
        x5 = self.down4(x4)     # [B, 1024, 14, 14]

        # Decoder
        x = self.up1(x5, x4)    # [B, 512, 28, 28]
        x = self.up2(x, x3)     # [B, 256, 56, 56]
        full_feature = self.project(self.adaptive_pool(x))  # [B, 768, 14, 14]
        x = self.up3(x, x2)     # [B, 128, 112, 112]
        x = self.up4(x, x1)     # [B, 64, 224, 224]
        
        out = {
            "full": full_feature, # single feature map for standard fusion, pooled to 14x14 to match output size of ViT branch
            "multiscale": [x3, x4], # encoder features x3 and x4 for multiscale fusion
        }
        return out





