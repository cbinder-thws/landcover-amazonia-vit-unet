import torch
import torch.nn as nn
from typing import Optional, Tuple

# Create patch embedding layer from a pretrained model for ViT branch
class PatchEmbedFromPretrained(nn.Module):
    def __init__(self, pretrained_patch_embed, in_channels: int=12):
        super().__init__()
        # Create new conv with desired in_channels
        self.patch_embed = nn.Conv2d(in_channels, pretrained_patch_embed.out_channels,
                                     kernel_size=pretrained_patch_embed.kernel_size,
                                     stride=pretrained_patch_embed.stride,
                                     padding=pretrained_patch_embed.padding,
                                     bias=(pretrained_patch_embed.bias is not None))
        with torch.no_grad():
            old_w = pretrained_patch_embed.weight  # [out_c, 3, k, k]
            old_b = pretrained_patch_embed.bias    # [out_c]
            
            # Compute new weights by averaging over original ImageNet-RGB-channels and replicating
            avg_w = old_w.mean(dim=1, keepdim=True)  # [out_c,1,k,k]
            new_w = avg_w.repeat(1, in_channels, 1, 1) / in_channels
            self.patch_embed.weight.copy_(new_w)
            if old_b is not None:
                self.patch_embed.bias.copy_(old_b) # type: ignore

    def forward(self, x):
        out = self.patch_embed(x)
        return out

# ViT Branch for Vision Transformer
class ViTBranch(nn.Module):
    def __init__(self, patch_embed, encoder, pos_embed, cls_token):
        
        super().__init__()
        self.patch_embed = patch_embed
        self.encoder = encoder
        self.pos_embed = nn.Parameter(pos_embed.clone())  # [1, N+1, D]
        self.cls_token = nn.Parameter(cls_token.clone())  # [1, 1, D]
        self.grid_size = int((pos_embed.shape[1] - 1) ** 0.5)

    def forward(self, x):
        B = x.size(0)
        pe = self.patch_embed(x)  # [B, D, H', W']
        
        # Flatten and transpose
        x_tokens = pe.flatten(2).transpose(1, 2)  # [B, N, D]
        
        # Prepare class tokens
        cls_tokens = self.cls_token.expand(B, -1, -1)  # [B, 1, D]

        x_seq = torch.cat([cls_tokens, x_tokens], dim=1)  # [B, N+1, D]

        # Add positional embedding
        x_seq = x_seq + self.pos_embed[:, : x_seq.size(1), :]

        # Encoder
        x_enc = self.encoder(x_seq)  # [B, N+1, D]

        # Separate CLS and patch tokens
        cls_out = x_enc[:, 0]  # [B, D]
        patch_tokens = x_enc[:, 1:, :]  # [B, N, D]


        # Reshape to grid
        patch_map = patch_tokens.permute(0, 2, 1).contiguous().view(B, -1, self.grid_size, self.grid_size)

        return patch_map, cls_out
