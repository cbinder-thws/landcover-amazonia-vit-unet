# models/decoder.py
# Different decoder types

import torch
import torch.nn as nn
import torch.nn.functional as F

""" Decoder Types Implementation
================================

Available decoder types (use in config['model']['decoder_type']):

1. Attention Decoder: "attention"
2. Multi-Head Attention Decoder: "multihead"
3. High-Resolution Attention Decoder: "highres"
4. ASPP Decoder: "aspp"
5. RemoteNet Decoder: "remotenet_dec_kumar2023"

Common Arguments:
- in_channels: Number of input channels
- cls_channels: Number of class token channels (optional)
- num_classes: Number of output classes  (default: 15)
- dropout: Dropout rate (default: 0.1)
- output_size: Size of the output feature map (default: 224, 224)
"""



# -------------------------------------------------------------------------------------------------------------
# Attention Decoder: "attention"

# Attention Block
# A simple attention block that applies a 1x1 convolution followed by a sigmoid activation to input feature map
class AttentionBlock(nn.Module):
    def __init__(self, in_channels):
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv2d(in_channels, in_channels, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.attn(x)

# Attention Decoder
# - ConvTranspose2d for upsampling
# - AttentionBlock to focus on relevant spatial regions
# - Dropout for regularization
# - Final 1x1 convolution to project to num_classes
# - Upsampling to original image resolution
class AttentionDecoder(nn.Module):
    def __init__(self, in_channels, cls_channels=None, num_classes=15, dropout=0.2):
        super().__init__()
        self.cls_proj = nn.Linear(cls_channels, in_channels * 14 * 14) if cls_channels else None  
        self.up1 = nn.ConvTranspose2d(in_channels, 128, kernel_size=2, stride=2)
        self.attn1 = AttentionBlock(128)
        self.drop1 = nn.Dropout2d(dropout)
        self.conv1 = nn.Sequential(nn.Conv2d(128, 128, kernel_size=3, padding=1), nn.GELU())

        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.attn2 = AttentionBlock(64)
        self.drop2 = nn.Dropout2d(dropout)
        self.conv2 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.GELU())

        self.up3 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.attn3 = AttentionBlock(32)
        self.drop3 = nn.Dropout2d(dropout)
        self.conv3 = nn.Sequential(nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.GELU())

        self.final = nn.Conv2d(32, num_classes, kernel_size=1, groups=1)

    def forward(self, x, cls_token=None):
        # class token projection to spatial feature map (optional) 
        if self.cls_proj is not None and cls_token is not None:
            B, C, H, W = x.shape
            cls_map = self.cls_proj(cls_token).view(B, C, H, W)    
            # add class token map to input feature map
            x = x + cls_map
            
        # ConvTranspose2D, AttentionBlock, Dropout, Conv2d
        x = self.up1(x); x = self.attn1(x); x = self.drop1(x); x = self.conv1(x)  
        x = self.up2(x); x = self.attn2(x); x = self.drop2(x); x = self.conv2(x)
        x = self.up3(x); x = self.attn3(x); x = self.drop3(x); x = self.conv3(x)
        
        # Final 1x1 Conv to project to num_classes
        x = self.final(x)   
        
        # Upsampling to original image resolution
        x = F.interpolate(x, size=(224, 224), mode="nearest") 
        
        return x
    
    
# -------------------------------------------------------------------------------------------------------------    
# Multi-Head Attention Decoder: "multihead"

# Multi-Head Self-Attention Block
# - Applies multi-head self-attention to input feature map
# - Uses Conv2d for query, key, value projections
# - Computes attention scores and applies them to value features
# - Projects output back to original channels
class MultiHeadSelfAttentionBlock(nn.Module):
    def __init__(self, dim, heads=4):
        super().__init__()
        
        self.heads = heads
        self.head_dim = dim // heads
        assert dim % heads == 0, "dim must be divisible by heads"
    
        self.query = nn.Conv2d(dim, dim, 1)
        self.key   = nn.Conv2d(dim, dim, 1)
        self.value = nn.Conv2d(dim, dim, 1)
        
        self.proj_out = nn.Sequential(
            nn.Conv2d(dim, dim, 1),
            nn.BatchNorm2d(dim)
        )
    def forward(self, x):
        
        B, C, H, W = x.shape
       
        # Reshape input to (B, heads, head_dim, H*W) for multi-head attention
        q = self.query(x).reshape(B, self.heads, self.head_dim, H * W)
        k = self.key(x).reshape(B, self.heads, self.head_dim, H * W)
        v = self.value(x).reshape(B, self.heads, self.head_dim, H * W)

        # Normalize Q and K (cosine attention style)
        q = F.normalize(q, dim=2)
        k = F.normalize(k, dim=2)
        # Compute attention scores and apply softmax
        attn_scores = torch.einsum("bhcn,bhcm->bhnm", q, k)

        # Numerical stabilization before softmax
        attn_scores = attn_scores - attn_scores.amax(dim=-1, keepdim=True)
        attn_weights = F.softmax(attn_scores, dim=-1)

        # Apply attention weights to value features
        out = torch.einsum("bhnm,bhcm->bhcn", attn_weights, v)
        out = out.reshape(B, C, H, W)

        if not torch.isfinite(out).all():
            raise RuntimeError("NaN detected in MultiHeadSelfAttentionBlock")

        return self.proj_out(out)

# Multi-Head Attention Decoder
# - Combines multi-head self-attention with upsampling and convolutional layers
# - Optionally adds class token projection to input feature map
# - Uses ConvTranspose2d for upsampling
# - Includes dropout for regularization
class MultiHeadAttentionDecoder(nn.Module):
    def __init__(self, in_channels, cls_channels=None, num_classes=15, dropout=0.2):
        super().__init__()
        heads=4    
        self.cls_proj = nn.Linear(cls_channels, in_channels * 14 * 14) if cls_channels else None

        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(in_channels, 128, kernel_size=2, stride=2),
            nn.BatchNorm2d(128),
            nn.GELU()
        )
        self.attn1 = MultiHeadSelfAttentionBlock(128, heads=heads)
        self.drop1 = nn.Dropout2d(dropout)
        self.conv1 = nn.Sequential(nn.Conv2d(128, 128, kernel_size=3, padding=1), nn.GELU())

        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),
            nn.BatchNorm2d(64),
            nn.GELU()
        )

        self.attn2 = MultiHeadSelfAttentionBlock(64, heads=heads)
        self.drop2 = nn.Dropout2d(dropout)
        self.conv2 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.GELU())

        self.up3 = nn.Sequential(
            nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2),
            nn.BatchNorm2d(32),
            nn.GELU()
        )

        self.attn3 = MultiHeadSelfAttentionBlock(32, heads=heads)
        self.conv3a = nn.Conv2d(32, 32, kernel_size=3, padding=1)

        self.drop3 = nn.Dropout2d(dropout)
        self.conv3 = nn.Sequential(nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.GELU())

        self.final = nn.Conv2d(32, num_classes, kernel_size=1)
        self.smooth = nn.Conv2d(num_classes, num_classes, kernel_size=3, padding=1)

    def forward(self, x, cls_token=None):
        #  add class token projection to input feature map (optional)
        if self.cls_proj is not None and cls_token is not None:   
            B, C, H, W = x.shape
            cls_map = self.cls_proj(cls_token).view(B, C, H, W)
            x = x + cls_map

        # Decoder steps: upsampling, multi-head attention, dropout, convolution
        x = self.up1(x)
        x = self.attn1(x)
        x = self.drop1(x)
        x = self.conv1(x)

        x = self.up2(x)
        x = self.attn2(x)
        x = self.drop2(x)
        x = self.conv2(x)

        x = self.up3(x)
        # x = self.attn3(x)   # not implemented to reduce computational requirements
        x = self.conv3a(x)

        x = self.drop3(x)
        x = self.conv3(x)

        # Final steps: 1x1 convolution to project to num_classes, followed by upsampling and smoothing
        x = self.final(x)
        x = F.interpolate(x, size=(224, 224), mode="nearest") 
        x = self.smooth(x)        
        return x
    
    
# -------------------------------------------------------------------------------------------------------------
# High Resolution Decoder: "highres"

# High Resolution Residual Block
# - Basic residual block with Conv-BN-GELU-Conv-BN structure
# - Adds skip connection to input feature map
class HighRes_ResidualBlock(nn.Module):
    """
    Basic Residual Block: Conv-BN-GELU-Conv-BN + skip connection
    """
    def __init__(self, channels):
        super().__init__()
        self.conv1 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(channels)
        self.GELU = nn.GELU()
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(channels)


    def forward(self, x):
        identity = x
        out = self.GELU(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        
        # add skip connection
        out += identity
        
        # apply GELU activation after adding skip connection
        out = self.GELU(out)
        return out

# High Resolution Decoder
# - Residual upsampling with ConvTranspose2d
# - Attention blocks (optional)
# - Class-aware smoothing with final convolution
# - Upsampling to original image resolution
class HighResDecoder(nn.Module):
    def __init__(self, in_channels, cls_channels=None, num_classes=15, dropout=0.2):
        super().__init__()
        self.cls_proj = nn.Linear(cls_channels, in_channels * 14 * 14) if cls_channels else None    # projects vits cls into spatial map and adds it to input feature map, adds global context into each spatial location

        self.up1 = nn.Sequential(                                                   
            nn.ConvTranspose2d(in_channels, 512, kernel_size=2, stride=2),  # spatial resolution 14->28, channels 768 ->512, starts decodigng by reintroducing spatial granularity 
            nn.BatchNorm2d(512),
            nn.GELU()
        )
        self.res1 = HighRes_ResidualBlock(512)

        self.up2 = nn.Sequential(
            nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2),  # 28->56
            nn.BatchNorm2d(256),
            nn.GELU()
        )
        self.res2 = HighRes_ResidualBlock(256)

        self.up3 = nn.Sequential(
            nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2),  # 56->112
            nn.BatchNorm2d(128),
            nn.GELU()
        )
        self.res3 = HighRes_ResidualBlock(128)
       
        self.up4 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2),   # 112->224
            nn.BatchNorm2d(64),
            nn.GELU()
        )
        self.res4 = HighRes_ResidualBlock(64)

        # attention before final prediction (optional)
        self.attn = nn.Sequential(                                                      # computes 224x224x64 attention mask and mutliplies it with features, suppreses irrelevant areas and enhances importatnt ones
            nn.Conv2d(64, 64, kernel_size=1),
            nn.Sigmoid()
        )

        self.dropout = nn.Dropout2d(dropout)                                            # adds regulraization to prevent overfitting
        self.final = nn.Conv2d(64, num_classes, kernel_size=1)                          # final 1x1 conv to project to num_classes (class_logits)
        self.smooth = nn.Conv2d(num_classes, num_classes, kernel_size=3, padding=1)     # smooths the final class logits to reduce patch artifacts

    def forward(self, x, cls_token=None):
        if self.cls_proj is not None and cls_token is not None:                         # optionally adds cls token by projection to input
            B, C, H, W = x.shape
            cls_map = self.cls_proj(cls_token).view(B, C, H, W)
            x = x + cls_map
            
        # Decoder steps: upsampling, residual block (Conv-BN-GELU-Conv-BN + skip connection), attention, dropout, final convolution
        x = self.up1(x)        
        x = self.res1(x)       
        x = self.up2(x)
        x = self.res2(x)
        x = self.up3(x)
        x = self.res3(x)
        
        x = self.up4(x)    
        x = self.res4(x)  

        # Attention smoothing, dropout and final convolution
        x = self.attn(x) * x
        x = self.dropout(x)
        x = self.final(x)

        # Smooth the final class logits to reduce artifacts and interpolate to original image resolution
        x = self.smooth(x)                                      
        x = F.interpolate(
            F.interpolate(x, scale_factor=0.25, mode="bilinear", align_corners=False),
            size=(224, 224), mode="bilinear", align_corners=False
        )
        return x


# -------------------------------------------------------------------------------------------------------------
# ASPP Decoder: "aspp"

# Atrous Spatial Pyramid Pooling (ASPP) Block
# - Applies atrous convolution with different dilation rates to capture multi-scale context
# - Uses BatchNorm and GELU for normalization and activation
class ASPPBlock(nn.Module):
    def __init__(self, in_channels, out_channels, dilation):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU()
        )

    def forward(self, x):
        return self.block(x)

# ASPP Decoder
# - Applies ASPP blocks to input feature map, ASPP blocks with different dilation rates to capture multi-scale context
# - Global average pooling to capture global context
# - Concatenates outputs from ASPP blocks and global pooling
# - Projects concatenated features to a lower dimension
# - Upsamples to original image resolution
# - Final convolution to project to num_classes
# - Smoothing convolution to reduce artifacts
class ASPPDecoder(nn.Module):
    def __init__(self, in_channels, cls_channels=None, num_classes=15, dropout=0.2):
        super().__init__()

        self.cls_proj = nn.Linear(cls_channels, in_channels * 14 * 14) if cls_channels else None

        self.aspp1 = ASPPBlock(in_channels, 256, dilation=1)
        self.aspp2 = ASPPBlock(in_channels, 256, dilation=6)
        self.aspp3 = ASPPBlock(in_channels, 256, dilation=12)
        self.aspp4 = ASPPBlock(in_channels, 256, dilation=18)

        self.global_pool = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU()
        )

        self.project = nn.Sequential(
            nn.Conv2d(256 * 5, 256, kernel_size=1, bias=False),
            nn.BatchNorm2d(256),
            nn.GELU(),
            nn.Dropout2d(p=dropout)
        )

        self.upsample = nn.Sequential(
            nn.ConvTranspose2d(256, 64, kernel_size=2, stride=2),  # 14->28
            nn.GELU(),
            nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2),   # 28->56
            nn.GELU(),
            nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2),   # 56->112
            nn.GELU(),
            nn.ConvTranspose2d(64, 64, kernel_size=2, stride=2),   # 112->224
            nn.GELU(),
        )

        self.classifier = nn.Conv2d(64, num_classes, kernel_size=1)
        self.smooth = nn.Sequential(
            nn.Conv2d(num_classes, num_classes, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(num_classes, num_classes, kernel_size=3, padding=1),
            nn.GELU(),
            nn.Conv2d(num_classes, num_classes, kernel_size=3, padding=1)
        )        

    def forward(self, x, cls_token=None):
        if self.cls_proj is not None and cls_token is not None:     # optionally adding class token 
            B, C, H, W = x.shape
            cls_map = self.cls_proj(cls_token).view(B, C, H, W)
            x = x + cls_map
            
        # Apply ASPP blocks
        x1 = self.aspp1(x)            
        x2 = self.aspp2(x)
        x3 = self.aspp3(x)
        x4 = self.aspp4(x)
        
        # Global average pooling and interpolation to match spatial dimensions
        x5 = self.global_pool(x)        
        x5 = F.interpolate(x5, size=x4.shape[-2:], mode='bilinear', align_corners=False)
        
        # Concatenate all features
        x_cat = torch.cat([x1, x2, x3, x4, x5], dim=1)   
        
        # Project, upsample, classify and smooth
        x = self.project(x_cat)
        x = self.upsample(x)    
        x = self.classifier(x)              
        x = self.smooth(x)
        return x


# -------------------------------------------------------------------------------------------------------------
# RemoteNet Decoder: "remotenet_dec_kumar2023"

# Global Local Attention Block inspired by \cite{kumarremotenetremotesensing2023}
# - Combines local multi-head self-attention and global channel attention
# - Applies local attention to input feature map
# - Computes global channel attention using adaptive average pooling
# - Concatenates local and global features and applies a 1x1 convolution to fuse
class remotenet_dec_kumar2023AttentionBlock(nn.Module):
    def __init__(self, dim, heads=4, reduction=16):
        super().__init__()
        self.local_attn = MultiHeadSelfAttentionBlock(dim, heads=heads)
        self.global_pool = nn.AdaptiveAvgPool2d(1)
        self.global_fc = nn.Sequential(
            nn.Linear(dim, dim // reduction, bias=False),
            nn.GELU(),
            nn.Linear(dim // reduction, dim, bias=False),
            nn.Sigmoid()
        )
        self.fuse = nn.Conv2d(dim * 2, dim, kernel_size=1)

    def forward(self, x):

        # Local Attention
        local = self.local_attn(x)
        
        # Global Channel Attention
        B, C, H, W = x.shape
        g = self.global_pool(x).view(B, C)
        g = self.global_fc(g).view(B, C, 1, 1)
        global_feature = x * g
        
        # Concatenate and fuse
        out = torch.cat([local, global_feature], dim=1)
        out = self.fuse(out)
        return out

# RemoteNet Decoder 
# - Combines upsampling with global-local attention blocks
# - Applies dropout for regularization
# - Final convolution to project to num_classes
# - Smoothing convolution to reduce artifacts
# - Upsampling to original image resolution
class remotenet_dec_kumar2023AttentionDecoder(nn.Module):
    def __init__(self, in_channels, cls_channels=None, num_classes=15, dropout=0.2):
        super().__init__()
        heads=4  
        
        self.cls_proj = nn.Linear(cls_channels, in_channels * 14 * 14) if cls_channels else None

        self.up1 = nn.ConvTranspose2d(in_channels, 128, kernel_size=2, stride=2)
        self.glattn1 = remotenet_dec_kumar2023AttentionBlock(128, heads=heads)
        self.drop1 = nn.Dropout2d(dropout)
        self.conv1 = nn.Sequential(nn.Conv2d(128,128,3,padding=1), nn.GELU())

        self.up2 = nn.ConvTranspose2d(128,64,kernel_size=2,stride=2)
        self.glattn2 = remotenet_dec_kumar2023AttentionBlock(64, heads=heads)
        self.drop2 = nn.Dropout2d(dropout)
        self.conv2 = nn.Sequential(nn.Conv2d(64,64,3,padding=1), nn.GELU())

        self.up3 = nn.ConvTranspose2d(64,32,kernel_size=2,stride=2)
        self.glattn3 = remotenet_dec_kumar2023AttentionBlock(32, heads=heads)
        self.drop3 = nn.Dropout2d(dropout)
        self.conv3 = nn.Sequential(nn.Conv2d(32,32,3,padding=1), nn.GELU())

        self.final = nn.Conv2d(32, num_classes, kernel_size=1)
        self.smooth = nn.Conv2d(num_classes, num_classes, kernel_size=3, padding=1)

    def forward(self, x, cls_token=None):
        
        if self.cls_proj is not None and cls_token is not None:
            B, C, H, W = x.shape
            cls_map = self.cls_proj(cls_token).view(B, C, H, W)
            x = x + cls_map
            
        # Decoder steps: upsampling, global-local attention, dropout, convolution
        x = self.up1(x)
        x = self.glattn1(x)
        x = self.drop1(x)
        x = self.conv1(x)

        x = self.up2(x)
        x = self.glattn2(x)
        x = self.drop2(x)
        x = self.conv2(x)

        x = self.up3(x)
        x = self.glattn3(x)
        x = self.drop3(x)
        x = self.conv3(x)
        
        # Final convolution, upsampling and smoothing
        x = self.final(x)

        x = F.interpolate(x, size=(224,224), mode='nearest')
        x = self.smooth(x)
        return x

