# models/fusion.py
# Fusion Blocks for dual-branch feature fusion

import torch
import torch.nn as nn
import torch.nn.functional as F


""" Fusion Blocks Implementation
================================
Available fusion types (use in config['model']['fusion_strategy']):

1. Concat Fusion: "concat"
    - Concatenates ViT and U-Net features along channel dimension + channel mixing
2. Asymmetric Gated Fusion: "asymmetric_gated"
    - Separate gating for ViT / U-Net features with learnable alpha
3. Attention Fusion: "attention"
    - Cross-Attention with ViT as query and U-Net features as keys/values
4. Multi-Scale Fusion: "multiscale"
    - Project multi-scale U-Net feature to ViT scale + Channel fusion
5. RemoteNet Fusion (Kumar et al. 2023 inspired): "remotenet_kumar2023"
    - Concat + Squeeze-and-Excitation (SE) channel attention
    - Pair with RemoteNet Decoder
6. Branch-Specific Global-Local Fusion (RemoteNet inspired): "branch_specific_remotenet_kumar2023"
    - Global (MHSA + SE) on ViT features, local Conv on U-Net features, concatenation + mixing
7. Weighted Multi-Scale Fusion (Zhang et al. 2020 inspired): "weighted_multiscale_zhang2020"
    - Learnable per-scale weights (softmax) + weighted sum
8. Multi-Scale Gated Fusion (Liu et al. 2022 inspired): "multiscale_gated_liu2022"
    - MSAF (per modality) + GFU to combine modalities
    
    
Common Arguments: 
- Feature tensor shapes are expected as (B, C, H, W) where B is batch size, C is number of channels, H is height, and W is width
- cls_token is expected to be of shape (B, 1, C) where B is batch size and C is number of channels
- If multi-scale inputs are used, a list of tensors are passed

"""



# -------------------------------------------------------------------------------------------------------------
# Concat Fusion Block: "concat"
# - Concatenates ViT and UNet features along channel dimension
# - Applies 1x1 Conv + BatchNorm + GELU for channel mixing
class ConcatFusionBlock(nn.Module):
    def __init__(self, in_channels, out_channels, decoder):
        super().__init__()
        self.channel_mix = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False), 
            nn.BatchNorm2d(out_channels),
            nn.GELU() 
        )
        self.decoder = decoder

    def forward(self, feat_vit, feat_unet, cls_token):
        fused = torch.cat([feat_vit, feat_unet], dim=1)
        mixed = self.channel_mix(fused)

        mixed = F.normalize(mixed, p=2, dim=1)  # optional L2 normalization
        return self.decoder(mixed, cls_token)

# -------------------------------------------------------------------------------------------------------------
# Asymmetric Gated Fusion Block: "asymmetric_gated"
# - Mixes ViT and UNet features with 1x1 Conv + BatchNorm + GELU
# - Applies separate gates for ViT and UNet features
# - Combines features with learnable alpha parameter
class AsymmetricGatedFusionBlock(nn.Module):
    def __init__(self, in_channels, out_channels, decoder):
        super().__init__()
        self.mix = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU()
        )
        self.gate_vit = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=1),
            nn.Sigmoid()
        )
        self.gate_unet = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=1),
            nn.Sigmoid()
        )
        self.alpha = nn.Parameter(torch.tensor(0.5))
        self.decoder = decoder

    def forward(self, feat_vit, feat_unet, cls_token):
        feat_vit = self.mix(feat_vit)
        feat_unet = self.mix(feat_unet)
        gate_vit = self.gate_vit(feat_vit)
        gate_unet = self.gate_unet(feat_unet)

        # Fused features with asymmetric gating, alpha controlling contribution of branches
        fused = self.alpha * gate_vit * feat_vit + (1 - self.alpha) * (1 - gate_unet) * feat_unet
        return self.decoder(fused, cls_token)


# -------------------------------------------------------------------------------------------------------------
# Attention Fusion Block: "attention"
# - Projects ViT and UNet features to a shared space
# - Applies BatchNorm after projection
# - Uses multi-head cross-attention (ViT as query, U-Net as key/value)
# - Final 1x1 Conv + BatchNorm + GELU before decoding
class AttentionFusionBlock(nn.Module):
    """
    Attention-based Fusion for LULC:
    - Projects ViT and UNet features to shared space.
    - Uses BatchNorm after projection.
    - Multi-head cross-attention (ViT as query, UNet as key/value).
    - Final 1×1 Conv + BatchNorm + GELU before decoding.
    """
    def __init__(self, in_channels, out_channels, decoder, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = out_channels // num_heads
        assert out_channels % num_heads == 0

        self.query_proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU()
        )
        self.key_proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU()
        )
        self.value_proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU()
        )
        self.out_proj = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU()
        )
        self.decoder = decoder

    def forward(self, feat_vit, feat_unet, cls_token):
        B, _, H, W = feat_vit.shape
        Q = self.query_proj(feat_vit)
        K = self.key_proj(feat_unet)
        V = self.value_proj(feat_unet)

        Q_flat = Q.flatten(2).transpose(1, 2)  # (B, HW, C)
        K_flat = K.flatten(2).transpose(1, 2)
        V_flat = V.flatten(2).transpose(1, 2)
         
        # Multi-head attention: [B, HW, C] x [B, C, HW] -> [B, HW, HW] 
        scaling = float(self.head_dim) ** 0.5

        attn_scores = torch.bmm(Q_flat, K_flat.transpose(1, 2)) / scaling
        
        # Apply softmax to get attention weights
        attn_weights = F.softmax(attn_scores, dim=-1)
        
        # Weighted sum of values
        fused = torch.bmm(attn_weights, V_flat)
        fused = fused.transpose(1, 2).view(B, -1, H, W)
        fused = self.out_proj(fused)
        return self.decoder(fused, cls_token)


# -------------------------------------------------------------------------------------------------------------
# Multi-Scale Fusion Block: "multiscale"
# - input: feat_vit, feat_unet_scales (256,512)
# - Projects ViT and UNet features to a common space
# - Applies attention to each UNet scale before fusion
# - Concatenates all features and applies 1x1 Conv + BatchNorm + GELU
class MultiScaleFusionBlock(nn.Module):
    def __init__(self, in_channels_vit, in_channels_unet_scales, out_channels, decoder):
        super().__init__()
        self.proj_vit = nn.Conv2d(in_channels_vit, out_channels, kernel_size=1, bias=False)
        self.proj_unet = nn.ModuleList([
            nn.Conv2d(c, out_channels, kernel_size=1, bias=False)
            for c in in_channels_unet_scales   # must be [256, 512]
        ])
        self.scale_attn = nn.ModuleList([
            nn.Sequential(
                nn.AdaptiveAvgPool2d(1),
                nn.Conv2d(out_channels, out_channels // 4, 1),
                nn.GELU(),
                nn.Conv2d(out_channels // 4, out_channels, 1),
                nn.Sigmoid()
            ) for _ in in_channels_unet_scales
        ])
        total_scales = 1 + len(in_channels_unet_scales)
        self.fusion_conv = nn.Conv2d(
            out_channels * total_scales, out_channels, kernel_size=3, padding=1, bias=False
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.GELU = nn.GELU()
        self.decoder = decoder

    def forward(self, feat_vit, feat_unet_scales, cls_token):
        vit_proj = self.proj_vit(feat_vit)
        fused = [vit_proj]        
        
        # Iterate over UNet scales, project and apply attention
        # Interpolate to match ViT feature size
        for idx, feat in enumerate(feat_unet_scales):
            u = self.proj_unet[idx](feat)
            u = F.interpolate(u, size=vit_proj.shape[-2:], mode="bilinear", align_corners=False)
            attn = self.scale_attn[idx](u)
            u = u * attn
            fused.append(u)
            
        # Concatenate all features along channel dimension
        x = torch.cat(fused, dim=1)
        
        # Apply final 1x1 Conv + BatchNorm + GELU
        x = self.fusion_conv(x)
        x = self.bn(x)
        x = self.GELU(x)
        return self.decoder(x, cls_token)


# -------------------------------------------------------------------------------------------------------------
# RemoteNet Fusion Block: "remotenet_kumar2023"
# - Inspired by RemoteNet Kumar et al. (2023)
# - Use only in conjunction with remotenet_dec_kumar2023AttentionBlock for Decoder
# - Concatenates ViT and UNet features along channel dimension
# - Applies 1x1 Conv + BatchNorm + GELU for channel mixing
# - Applies channel attention (Squeeze-and-Excitation)
# - Only use with RemoteNetDecoder
class RemoteNetFusionBlock_kumar2023(nn.Module):

    def __init__(self, in_channels, out_channels, decoder, reduction=16):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU()
        )
        
        # Squeeze-and-Excitation (SE) block for channel attention
        # Reduces channels by `reduction` factor, then restores to original size
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(out_channels, out_channels // reduction, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(out_channels // reduction, out_channels, kernel_size=1, bias=False),
            nn.Sigmoid()
        )
        self.decoder = decoder

    def forward(self, feat_vit, feat_unet, cls_token):
        # Concatenate along channel dimension
        fused = torch.cat([feat_vit, feat_unet], dim=1)     # (B, C1+C2, H, W)

        mixed = self.proj(fused)                            # (B, out_channels, H, W)
        # Apply channel attention
        attn = self.channel_attn(mixed)                     # (B, out_channels, 1, 1)
        # Channel-wise scaling
        mixed = mixed * attn                                # Channel-wise scaling
        return self.decoder(mixed, cls_token)


# -------------------------------------------------------------------------------------------------------------
# Branch-specific Fusion Block inspired by RemoteNet Kumar et al. (2023): "branch_specific_remotenet_kumar2023"

# Multi-Head Self-Attention for ViT features
# - Splits channels into `heads` parts, applies scaled dot-product attention per head
# - Typical use: C divisible by heads 
class MultiHeadSelfAttentionBlock(nn.Module):
    def __init__(self, dim, heads=4):
        super().__init__()
        assert dim % heads == 0, "dim must be divisible by heads"
        self.heads = heads
        self.head_dim = dim // heads

        # Query, Key, Value as 1x1 Convs (project C -> C, grouped by head)
        self.query = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.key   = nn.Conv2d(dim, dim, kernel_size=1, bias=False)
        self.value = nn.Conv2d(dim, dim, kernel_size=1, bias=False)

        self.proj_out = nn.Conv2d(dim, dim, kernel_size=1, bias=False)  

    def forward(self, x):
        B, C, H, W = x.shape

        # Project to queries, keys, values and reshape for heads
        q = self.query(x).reshape(B, self.heads, self.head_dim, H * W)
        k = self.key(x).reshape(B, self.heads, self.head_dim, H * W)
        v = self.value(x).reshape(B, self.heads, self.head_dim, H * W)

        # Scaled dot-product attention: [B, heads, HW, HW]
        attn_scores = torch.einsum("bhcn,bhcm->bhnm", q, k) / (self.head_dim ** 0.5)
        attn_weights = F.softmax(attn_scores, dim=-1)

        # Weighted sum of values
        out = torch.einsum("bhnm,bhcm->bhcn", attn_weights, v)
        out = out.reshape(B, C, H, W)  # Merge heads back

        # Output projection
        out = self.proj_out(out)
        return out

# Global Attention Block for ViT features
# - Applies Multi-Head Self-Attention (MHSA) to extract global context
# - Applies channel attention (Squeeze-and-Excitation) to enhance feature representation
class GlobalAttentionBlock(nn.Module):
    def __init__(self, dim, heads=4, reduction=16):
        super().__init__()
        self.mhsa = MultiHeadSelfAttentionBlock(dim, heads=heads)
        self.channel_attn = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(dim, dim // reduction, kernel_size=1, bias=False),
            nn.GELU(),
            nn.Conv2d(dim // reduction, dim, kernel_size=1, bias=False),
            nn.Sigmoid()
        )

    def forward(self, x):
        # MHSA for global spatial context
        x = self.mhsa(x)
        # Channel attention
        attn = self.channel_attn(x)
        x = x * attn
        return x

# Local Convolution Block for UNet features
# - Applies local convolutions to refine UNet features
# - Uses 3x3 convolutions with BatchNorm and GELU
class LocalConvBlock(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU(),
            nn.Conv2d(dim, dim, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(dim),
            nn.GELU()
        )
    def forward(self, x):
        return self.conv(x)

# Global-Local Fusion Block inspired by RemoteNet Kumar et al. (2023): "branch_specific_remotenet_kumar2023"
# - Combines global ViT features with local UNet features
# - Applies GlobalAttentionBlock to ViT features
# - Applies LocalConvBlock to UNet features
# - Concatenates both and applies 1x1 Conv + BatchNorm + GELU
class GlobalLocalBranch_RemoteNetInspired_kumar2023(nn.Module):
    def __init__(self, vit_channels, unet_channels, out_channels, decoder, heads=4):
        super().__init__()
        self.vit_global = GlobalAttentionBlock(vit_channels, heads=heads)
        self.unet_local = LocalConvBlock(unet_channels)
        self.proj = nn.Sequential(
            nn.Conv2d(vit_channels + unet_channels, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.GELU()
        )
        self.decoder = decoder

    def forward(self, feat_vit, feat_unet, cls_token=None):
        vit_global = self.vit_global(feat_vit)

        unet_local = self.unet_local(feat_unet)
        fused = torch.cat([vit_global, unet_local], dim=1)
        fused = self.proj(fused)
        return self.decoder(fused, cls_token)


# Weighted Multi-Scale Fusion Block inspired by cite{zhangImprovedRemoteSensing2020}: "weighted_multiscale_zhang2020"
# - Combines features from multiple scales (ViT + UNet)
# - Each scale gets a 1x1 Conv projection to a common channel size
# - Each scale has a trainable weight parameter
# - Features are weighted summed and normalized
# - Optionally applies spatial/channel attention after fusion
class WeightedMultiScaleFusionBlock_zhang2020(nn.Module):
    def __init__(self, in_channels_vit, in_channels_unet_scales, out_channels, decoder, norm_weights=True):
        super().__init__()
        # norm_weights: if True, applies softmax to scale weights
        self.norm_weights = norm_weights
        # total scales = 1 ViT + 2 UNet scales
        self.n_scales = 1 + len(in_channels_unet_scales) 
        # Projections to common channel size
        self.proj_vit = nn.Conv2d(in_channels_vit, out_channels, kernel_size=1, bias=False)
        self.proj_unet = nn.ModuleList([
            nn.Conv2d(c, out_channels, kernel_size=1, bias=False)
            for c in in_channels_unet_scales
        ])
        
        # learnable scale weights, initially equal distribution
        self.scale_weights = nn.Parameter(torch.ones(self.n_scales) / self.n_scales)

        self.bn = nn.BatchNorm2d(out_channels)
        self.GELU = nn.GELU()
        self.decoder = decoder

    def forward(self, feat_vit, feat_unet_scales, cls_token):
        # projection of all scales to the same channel size
        fmaps = [self.proj_vit(feat_vit)]
        
        # Interpolate UNet features to match ViT feature size
        for idx, feat in enumerate(feat_unet_scales):
            u = self.proj_unet[idx](feat)
            u = F.interpolate(u, size=fmaps[0].shape[-2:], mode="bilinear", align_corners=False)
            fmaps.append(u)

        # Weighted fusion by Zhang et al. (2020)
        weights = torch.softmax(self.scale_weights, dim=0) if self.norm_weights else self.scale_weights
        
        # fusion by weighted sum
        fused = sum(w * f for w, f in zip(weights, fmaps))

        x = self.bn(fused)
        x = self.GELU(x)
        return self.decoder(x, cls_token)


# -------------------------------------------------------------------------------------------------------------
# Multiscale gated Fusion inspired by \cite{liuMultimodalLandCover2022}: "multiscale_gated_liu2022"

# Gated Fusion Unit (GFU)
# - Combines main and auxiliary features with a gating mechanism
# - Ensures both features have the same spatial size
# - Concatenates features, applies 1x1 Conv + Sigmoid gate
# - Returns gated combination of main and auxiliary features
class GatedFusionUnit_liu2022(nn.Module):

    def __init__(self, channels):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(channels * 2, channels, 1, bias=False),
            nn.Sigmoid()
        )
    def forward(self, main_feat, aux_feat):
        # interpolate auxiliary feature to match main feature size
        if main_feat.shape[-2:] != aux_feat.shape[-2:]:
            aux_feat = F.interpolate(aux_feat, size=main_feat.shape[-2:], mode='bilinear', align_corners=False)
        concat = torch.cat([main_feat, aux_feat], dim=1)
        
        # apply 1x1 Conv + Sigmoid gate
        gate = self.gate(concat)
        return main_feat + gate * aux_feat

# -------------------------------------------------------------------------------------------------------------
# Multi-Scale Attention Fusion Block (MSAF) for Liu et al. (2022)
# - Combines features from multiple scales using attention
# - Projects each scale to a common channel size
# - Applies attention to pooled features to compute scale weights
# - Returns weighted sum of features across scales
class MultiScaleAttentionBlock_liu2022(nn.Module):
    def __init__(self, in_channels_list, out_channels):
        super().__init__()
        self.n_scales = len(in_channels_list)
        self.proj = nn.ModuleList([
            nn.Conv2d(c, out_channels, 1, bias=False)
            for c in in_channels_list
        ])
        self.attn_fc = nn.Linear(out_channels, self.n_scales, bias=False)

    def forward(self, feat_list):        
        # Poject features to common channel size and spatial resolution
        target_size = feat_list[0].shape[-2:]
        feats = []
        for idx, feat in enumerate(feat_list):
            f = self.proj[idx](feat)
            if f.shape[-2:] != target_size:
                f = F.interpolate(f, size=target_size, mode='bilinear', align_corners=False)
            feats.append(f)
            
        # Stack features and compute attention weights
        stack = torch.stack(feats, dim=1)        

        # Pool features across spatial dimensions
        pooled = stack.mean(dim=[3,4])          
        pooled_mean = pooled.mean(dim=1)        

        # Compute attention logits and weights
        attn_logits = self.attn_fc(pooled_mean) 
        attn_weights = torch.softmax(attn_logits, dim=-1)  
        attn_weights = attn_weights.unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)  
        
        # Apply attention weights to the stacked features
        out = (stack * attn_weights).sum(dim=1)  
        return out

# Fusion Block combining Multi-Scale Attention Fusion (MSAF) and Gated Fusion Unit (GFU)
# - feat_vit_scales: List of ViT features (e.g. [vit] or [vit_x1, vit_x2])
# - feat_unet_scales: List of U-Net features (e.g. [unet_x1, unet_x2])
# - Uses MSAF for each modality and GFU to combine them  
# - Returns fused feature for decoder
class FusionBlock_liu2022(nn.Module):
    def __init__(self,
                 vit_in_channels,      # list of channels per ViT scale
                 unet_in_channels,     # list of channels per U-Net scale
                 out_channels,
                 decoder):
        super().__init__()
        self.vit_msaf = MultiScaleAttentionBlock_liu2022(vit_in_channels, out_channels)
        self.unet_msaf = MultiScaleAttentionBlock_liu2022(unet_in_channels, out_channels)
        self.gfu = GatedFusionUnit_liu2022(out_channels)
        self.decoder = decoder

    def forward(self, feat_vit_scales, feat_unet_scales, cls_token):
        # Apply MSAF to both ViT and U-Net features
        vit_out = self.vit_msaf(feat_vit_scales)
        unet_out = self.unet_msaf(feat_unet_scales)
        
        # Apply Gated Fusion Unit to combine features
        fused = self.gfu(vit_out, unet_out)
        return self.decoder(fused, cls_token)