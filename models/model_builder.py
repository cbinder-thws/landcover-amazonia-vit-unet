# models/model_builder.py

import torch
import os
from data.reference_info import num_classes
from models.fusion import ConcatFusionBlock, AsymmetricGatedFusionBlock, AttentionFusionBlock, MultiScaleFusionBlock, RemoteNetFusionBlock_kumar2023, GlobalLocalBranch_RemoteNetInspired_kumar2023, WeightedMultiScaleFusionBlock_zhang2020, FusionBlock_liu2022
from models.decoder import AttentionDecoder, HighResDecoder, ASPPDecoder, remotenet_dec_kumar2023AttentionDecoder, MultiHeadAttentionDecoder #, RemoteNetEfficientDecoder
from models.vit_branch import ViTBranch
from models.unet_branch import UNetBranch
from torch import nn
import torch.nn.functional as F 


# Select decoder based on type
def get_decoder(decoder_type, in_channels, cls_channels, num_classes, dropout=0.1):
    if decoder_type == "attention":
        return AttentionDecoder(in_channels, cls_channels, num_classes, dropout)
    elif decoder_type == "highres":
        return HighResDecoder(in_channels, cls_channels, num_classes, dropout)
    elif decoder_type == "aspp":
        return ASPPDecoder(in_channels, cls_channels, num_classes, dropout)
    elif decoder_type == "remotenet_dec_kumar2023":
        return remotenet_dec_kumar2023AttentionDecoder(in_channels, cls_channels, num_classes, dropout)
    elif decoder_type == "multihead":
        return MultiHeadAttentionDecoder(in_channels, cls_channels, num_classes, dropout)
    else:
        raise ValueError(f"Unknown decoder_type: {decoder_type}")

# Select fusion block based on strategy
def build_architecture(strategy, in_channels, out_channels,
                       decoder_type="highres", decoder_dropout=0.1, num_classes=15):
    if strategy == "concat":
        decoder = get_decoder(decoder_type, out_channels, out_channels, num_classes, decoder_dropout)
        return ConcatFusionBlock(in_channels * 2, out_channels, decoder)
    
    elif strategy == "asymmetricgated":
        decoder = get_decoder(decoder_type, out_channels, out_channels, num_classes, decoder_dropout)
        return AsymmetricGatedFusionBlock(in_channels, out_channels, decoder)
    
    elif strategy == "attention":
        decoder = get_decoder(decoder_type, out_channels, out_channels, num_classes, decoder_dropout)
        return AttentionFusionBlock(in_channels, out_channels, decoder, num_heads=4)
    
    elif strategy == "multiscale":
        num_scales=2
        decoder = get_decoder(
            decoder_type,
            in_channels=out_channels,
            cls_channels=out_channels,
            num_classes=num_classes,
            dropout=decoder_dropout
        )
        return MultiScaleFusionBlock(
            in_channels_vit=in_channels,
            in_channels_unet_scales=[256, 512][:num_scales],
            out_channels=out_channels,
            decoder=decoder
        )
        
    elif strategy == "weighted_multiscale_zhang2020": 
        num_scales=2
        decoder = get_decoder(
            decoder_type,
            in_channels=out_channels,
            cls_channels=out_channels,
            num_classes=num_classes,
            dropout=decoder_dropout
        )
        return WeightedMultiScaleFusionBlock_zhang2020(
            in_channels_vit=in_channels,
            in_channels_unet_scales=[256, 512][:num_scales],  
            out_channels=out_channels,
            decoder=decoder,
            norm_weights=True
        )
        
    elif strategy == "multiscale_gated_liu2022":
        num_scales = 2
        vit_in_channels = [out_channels]      # only one scale for ViT branch
        unet_in_channels = [256, 512]         # scales from UNetBranch (corresponds to x3, x4)
        decoder = get_decoder(
            decoder_type,
            in_channels=out_channels,
            cls_channels=out_channels,
            num_classes=num_classes,
            dropout=decoder_dropout
        )
        return FusionBlock_liu2022(
            vit_in_channels=vit_in_channels,
            unet_in_channels=unet_in_channels[:num_scales],
            out_channels=out_channels,
            decoder=decoder
        )
        
    elif strategy == "remotenet_kumar2023": # use with remotenet_dec_kumar2023 Decoder
        decoder = get_decoder("remotenet_dec_kumar2023", out_channels, out_channels, num_classes, decoder_dropout)  #
        return RemoteNetFusionBlock_kumar2023(in_channels * 2, out_channels, decoder)
    
    elif strategy == "branch_specific_remotenet_kumar2023": 
        decoder = get_decoder("highres", out_channels, out_channels, num_classes, decoder_dropout)
        return GlobalLocalBranch_RemoteNetInspired_kumar2023(
            vit_channels=out_channels,
            unet_channels=out_channels,
            out_channels=out_channels,
            decoder=decoder,
            heads=4 
        )
        
    else:
        raise ValueError(f"Unknown fusion strategy: {strategy}")


# Construction of ViT + UNet dual branch model
# - Combines features from both branches
# - Uses a fusion block to merge features
# - Applies a decoder to produce the final output
# - Includes auxiliary heads for joint loss 
class ViTUNetDualBranchModel(nn.Module):
    def __init__(self, vit_encoder, patch_embed, pos_embed, cls_token,
                 fusion_strategy, num_classes, decoder_type="highres", decoder_dropout=0.1,
                 out_channels=768):
        super().__init__()
        self.fusion_strategy = fusion_strategy
        self.out_channels = out_channels
        self.num_classes = num_classes
        self.cls_token = cls_token
    
        self.vit_branch = ViTBranch(patch_embed, vit_encoder, pos_embed, cls_token)
        self.unet_branch = UNetBranch(in_channels=10, n_classes=num_classes, out_channels=out_channels)

        # Build the fusion and decoder architecture
        self.architecture = build_architecture(
            strategy=fusion_strategy,
            in_channels=out_channels,
            out_channels=out_channels,
            decoder_type=decoder_type,
            decoder_dropout=decoder_dropout,
            num_classes=num_classes
        )
        
        # Auxiliary heads for joint loss
        self.aux_head_vit = nn.Conv2d(out_channels, num_classes, kernel_size=1)
        self.aux_head_unet = nn.Conv2d(out_channels, num_classes, kernel_size=1)

    def forward(self, s1, s2, return_aux=False):
        # Forward pass through the ViT and UNet branches
        feat_vit, cls = self.vit_branch(s1)
        feat_unet_dict = self.unet_branch(s2)
        
        # Fusion block based on the selected strategy
        if self.fusion_strategy in ["multiscale","weighted_multiscale_zhang2020"]:
            main_out = self.architecture(feat_vit, feat_unet_dict["multiscale"], cls)
        elif self.fusion_strategy in ["multiscale_gated_liu2022"]:
            main_out = self.architecture([feat_vit], feat_unet_dict["multiscale"], cls)
        else:
            main_out = self.architecture(feat_vit, feat_unet_dict["full"], cls)

        # Auxiliary heads for joint loss (optional)
        if return_aux:
            aux_vit = F.interpolate(self.aux_head_vit(feat_vit), size=(224, 224), mode="bilinear", align_corners=False)
            aux_unet = F.interpolate(self.aux_head_unet(feat_unet_dict["full"]), size=(224, 224), mode="bilinear", align_corners=False)
            return main_out, aux_vit, aux_unet
        else:
            return main_out

# Build complete architecture from config
def build_architecture_from_config(config, vit_encoder, patch_embed, pos_embed, cls_token):
    fusion_strategy = config["model"].get("fusion_strategy", "concat")
    decoder_type = config["model"].get("decoder_type", "highres")
    decoder_dropout = config["model"].get("decoder_dropout", 0.1)

    return ViTUNetDualBranchModel(
            vit_encoder=vit_encoder,
            patch_embed=patch_embed,
            pos_embed=pos_embed,
            cls_token=cls_token,
            fusion_strategy=fusion_strategy,
            num_classes=num_classes,
            decoder_type=decoder_type,
            decoder_dropout=decoder_dropout)

# Freeze ViT layers
def vit_freeze_layers(vit_model, num_layers_to_freeze):
    # Freeze patch embedding and positional embedding
    if hasattr(vit_model, 'patch_embed'):
        for param in vit_model.patch_embed.parameters():
            param.requires_grad = False
    if hasattr(vit_model, 'pos_embed'):
        vit_model.pos_embed.requires_grad = False

    # Freeze N encoder blocks
    if hasattr(vit_model, 'encoder') and hasattr(vit_model.encoder, 'layers'):
        for i, block in enumerate(vit_model.encoder.layers):
            if i < num_layers_to_freeze:
                for param in block.parameters():
                    param.requires_grad = False

# Save ViT encoder weights
def save_vit_encoder_weights(model, save_path):
    try:
        vit_encoder = model.vit_branch.encoder
    except AttributeError:
        raise ValueError("Model does not have a vit_branch.encoder")

    os.makedirs(save_path, exist_ok=True)
    vit_path = os.path.join(save_path, "vit_encoder.pth")
    torch.save(vit_encoder.state_dict(), vit_path)
    print(f"Saved ViT encoder weights to: {vit_path}")

# Load fine-tuned ViT weights
def load_finetuned_vit(model, weight_path):
    print(f"Loading fine-tuned ViT from: {weight_path}")
    state_dict = torch.load(weight_path, map_location="cpu")
    if 'model_state_dict' in state_dict:
        state_dict = state_dict['model_state_dict']
    model.load_state_dict(state_dict, strict=False)