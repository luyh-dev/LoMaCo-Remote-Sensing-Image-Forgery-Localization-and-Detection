"""Spatial Transformer for FLDCF's content-prior-fused shallow features.

Contract: [B,64,128,128] -> [B,512,33,33].
Only spatial self-attention; no CLS, band, sensor or cross-attention tokens.
"""
import torch
from torch import nn
from torch.nn import functional as F


class HybridViTEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed_dim = 256
        self.grid_size = (32, 32)
        # Non-overlapping 4x4 blocks of the fused H/2 feature, not raw pixels.
        self.patch_embed = nn.Conv2d(64, self.embed_dim, kernel_size=4, stride=4)
        self.pos_embed = nn.Parameter(torch.zeros(1, 1024, self.embed_dim))
        layer = nn.TransformerEncoderLayer(
            d_model=self.embed_dim, nhead=8, dim_feedforward=1024,
            dropout=0.1, activation="gelu", batch_first=True, norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            layer, num_layers=4, norm=nn.LayerNorm(self.embed_dim),
            enable_nested_tensor=False,
        )
        self.projection = nn.Sequential(
            nn.Conv2d(self.embed_dim, 512, kernel_size=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
        )
        self.reset_parameters()

    def reset_parameters(self):
        # Encoder layers are cloned by PyTorch; initialize each independently.
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv2d)):
                nn.init.xavier_uniform_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, (nn.LayerNorm, nn.BatchNorm2d)):
                nn.init.ones_(module.weight)
                nn.init.zeros_(module.bias)
        for layer in self.transformer.layers:
            nn.init.xavier_uniform_(layer.self_attn.in_proj_weight)
            nn.init.zeros_(layer.self_attn.in_proj_bias)
        nn.init.normal_(self.pos_embed, std=0.02)

    def forward(self, fused_feature):
        if fused_feature.ndim != 4 or tuple(fused_feature.shape[1:]) != (64, 128, 128):
            raise ValueError("HybridViTEncoder expects fused features [B,64,128,128]")
        feature = self.patch_embed(fused_feature)       # [B,256,32,32]
        batch, channels, height, width = feature.shape
        tokens = feature.flatten(2).transpose(1, 2)    # [B,1024,256]
        tokens = tokens + self.pos_embed
        tokens = self.transformer(tokens)             # [B,1024,256]
        feature = tokens.transpose(1, 2).reshape(batch, channels, height, width)
        feature = self.projection(feature)            # [B,512,32,32]
        return F.interpolate(feature, size=(33, 33), mode="bilinear", align_corners=True)
