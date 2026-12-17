"""RS-TOR adaptation of Nam et al., M2SFormer (ICCV 2025).

Skip and decoder design follows Inha-CVAI/M2SFormer_ICCV2025/model_list/m2sformer.py.
The difficulty score follows the edge-weighted reduction in paper Algorithm 1.
"""

import json
import math

import timm
import torch
from safetensors.torch import load_file
from timm.models.pvt_v2 import Block
from torch import nn
from torch.nn import functional as F


PVT_CHANNELS = (64, 128, 320, 512)
# First 16 pairs in the upstream ranked top-frequency table, before scaling by H/7 and W/7.
TOP_16 = ((0, 0), (0, 1), (6, 0), (0, 5), (0, 2), (1, 0), (1, 2), (4, 0),
          (5, 0), (1, 6), (3, 0), (0, 4), (0, 6), (0, 3), (3, 5), (2, 2))


def resize(feature, size):
    if feature.shape[-2:] == tuple(size):
        return feature
    return F.interpolate(feature, size=size, mode="bilinear", align_corners=True)


def dct_axis(size, freq):
    positions = torch.arange(size, dtype=torch.float64) + .5
    return torch.cos(math.pi * freq * positions / size) * math.sqrt((1 if freq == 0 else 2) / size)


class MultiSpectralAttention(nn.Module):
    def __init__(self, channels, resolution, reduction):
        super().__init__()
        bases = [torch.outer(dct_axis(resolution, u * resolution // 7),
                             dct_axis(resolution, v * resolution // 7)) for u, v in TOP_16]
        self.register_buffer("dct_bases", torch.stack(bases).float(), persistent=False)
        self.channel_gate = nn.Sequential(
            nn.Conv2d(channels, channels // reduction, 1, bias=False), nn.ReLU(inplace=True),
            nn.Conv2d(channels // reduction, channels, 1, bias=False),
        )

    def forward(self, feature):
        average = maximum = 0
        for basis in self.dct_bases.to(dtype=feature.dtype):
            spectrum = feature * basis
            average = average + F.adaptive_avg_pool2d(spectrum, 1)
            maximum = maximum + F.adaptive_max_pool2d(spectrum, 1)
        n = self.dct_bases.shape[0]
        gate = (self.channel_gate(average / n) + self.channel_gate(maximum / n)).sigmoid()
        return feature * gate


class SpatialScale(nn.Module):
    def __init__(self, channels, level, min_channel, min_resolution):
        super().__init__()
        self.factor = 2 ** level
        self.min_resolution = min_resolution
        inner = max(channels // self.factor, min_channel)
        dilation = level + 1
        self.features = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=dilation, dilation=dilation, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU(inplace=True),
            nn.Conv2d(channels, inner, 1, bias=False), nn.BatchNorm2d(inner), nn.ReLU(inplace=True),
        )
        self.spatial_gate = nn.Sequential(nn.Conv2d(inner, 1, 1, bias=False), nn.Sigmoid())
        self.alpha = nn.Parameter(torch.ones(1))
        self.beta = nn.Parameter(torch.ones(1))
        self.restore_channels = nn.Sequential(
            nn.Conv2d(inner, channels, 1, bias=False),
            nn.BatchNorm2d(channels), nn.ReLU(inplace=True),
        )

    def forward(self, feature):
        if min(feature.shape[-2:]) // self.factor >= self.min_resolution:
            feature = F.avg_pool2d(feature, self.factor, stride=self.factor)
        feature = self.features(feature)
        gate = self.spatial_gate(feature)
        # Upstream learns gains for the attended and complementary spatial responses.
        return self.restore_channels(feature * gate * self.alpha + feature * (1 - gate) * self.beta)


class MultiScaleAttention(nn.Module):
    def __init__(self, channels, branches, min_channel, min_resolution):
        super().__init__()
        self.branches = nn.ModuleList(
            SpatialScale(channels, level, min_channel, min_resolution) for level in range(branches)
        )

    def forward(self, feature):
        size = feature.shape[-2:]
        refined = sum(resize(branch(feature), size) for branch in self.branches)
        return feature + refined / len(self.branches)


class M2SSkipConnection(nn.Module):
    def __init__(self, skip_channels, target_resolution, scale_branches, min_channel, min_resolution,
                 frequency_branches, frequency_selection, reduction):
        super().__init__()
        if frequency_branches != len(TOP_16) or frequency_selection != "top":
            raise ValueError("M2SFormer_RS uses the official top-16 frequency table")
        self.target = (target_resolution, target_resolution)
        self.projections = nn.ModuleList(
            nn.Sequential(nn.Conv2d(channels, skip_channels, 1),
                          nn.BatchNorm2d(skip_channels), nn.ReLU(inplace=True))
            for channels in PVT_CHANNELS
        )
        channels = len(PVT_CHANNELS) * skip_channels
        self.spectral = MultiSpectralAttention(channels, target_resolution, reduction)
        self.spatial = MultiScaleAttention(channels, scale_branches, min_channel, min_resolution)

    def forward(self, features):
        projected = [resize(layer(feature), self.target)
                     for layer, feature in zip(self.projections, features, strict=True)]
        # Both attentions see the same ordered, concatenated four-stage representation.
        enhanced = self.spatial(self.spectral(torch.cat(projected, dim=1)))
        return tuple(resize(part, original.shape[-2:])
                     for part, original in zip(enhanced.chunk(4, dim=1), features, strict=True))


def sobel_kernels():
    return torch.tensor([[[[1., 0., -1.], [2., 0., -2.], [1., 0., -1.]]],
                         [[[1., 2., 1.], [0., 0., 0.], [-1., -2., -1.]]]])


class EdgeAwareDifficulty(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("sobel", sobel_kernels(), persistent=False)

    @torch.no_grad()
    def forward(self, predicted_prior):
        with torch.autocast(device_type=predicted_prior.device.type, enabled=False):
            prior = predicted_prior.float()
            sobel = self.sobel.float()
            gx, gy = F.conv2d(prior, sobel, padding=1).split(1, dim=1)
            gxx, gxy = F.conv2d(gx, sobel, padding=1).split(1, dim=1)
            _, gyy = F.conv2d(gy, sobel, padding=1).split(1, dim=1)
            gx2, gy2 = gx.square(), gy.square()
            magnitude2 = gx2 + gy2
            edge = magnitude2.sqrt()
            numerator = gx2 * gyy - 2 * gx * gy * gxy + gy2 * gxx
            curvature = numerator / (magnitude2.pow(1.5) + 1e-8)
            dims = (1, 2, 3)
            score = ((curvature * edge).sum(dims) / edge.sum(dims).clamp_min(1e-8)).sigmoid()
            return score, score >= .5


class SingleSampleSafeBatchNorm(nn.BatchNorm2d):
    def forward(self, value):
        # Text gates are [B,C,1,1]; normal training BN is undefined on a final batch of one.
        if self.training and value.shape[0] == 1:
            return F.batch_norm(value, self.running_mean, self.running_var, self.weight,
                                self.bias, training=False, eps=self.eps)
        return super().forward(value)


def init_transformer_weights(module):
    if isinstance(module, nn.Linear):
        nn.init.trunc_normal_(module.weight, std=.02)
    elif isinstance(module, nn.Conv2d):
        fan_out = math.prod(module.kernel_size) * module.out_channels // module.groups
        nn.init.normal_(module.weight, std=math.sqrt(2 / fan_out))
    else:
        return
    if module.bias is not None:
        nn.init.zeros_(module.bias)


class DGADecoderStage(nn.Module):
    def __init__(self, in_channels, skip_channels, out_channels, heads, reduction):
        super().__init__()
        self.patch_projection = nn.Conv2d(in_channels + skip_channels, out_channels, 3, padding=1)
        self.patch_norm = nn.LayerNorm(out_channels)
        self.transformer = Block(out_channels, heads, sr_ratio=1, qkv_bias=False,
                                 norm_layer=nn.LayerNorm)
        self.output_norm = nn.LayerNorm(out_channels)
        gate_channels = out_channels // reduction
        self.attention_map = nn.Sequential(
            nn.Conv2d(300, gate_channels, 1), SingleSampleSafeBatchNorm(gate_channels),
            nn.ReLU(inplace=True), nn.Conv2d(gate_channels, out_channels, 1), nn.Sigmoid(),
        )
        self.patch_projection.apply(init_transformer_weights)
        self.transformer.apply(init_transformer_weights)

    def forward(self, preceding, skip, text_embedding):
        joined = torch.cat((resize(preceding, skip.shape[-2:]), skip), dim=1)
        projected = self.patch_projection(joined)
        height, width = projected.shape[-2:]
        tokens = self.patch_norm(projected.flatten(2).transpose(1, 2))
        tokens = self.output_norm(self.transformer(tokens, [height, width]))
        feature = tokens.transpose(1, 2).reshape(projected.shape)
        return feature * self.attention_map(text_embedding[:, :, None, None])


class PVTEncoder(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.backbone = timm.create_model("pvt_v2_b2.in1k", pretrained=False)
        if weights is not None:
            self.backbone.load_state_dict(load_file(str(weights)), strict=True)
        self.backbone.reset_classifier(0)
        cfg = self.backbone.pretrained_cfg
        self.register_buffer("mean", torch.tensor(cfg["mean"]).reshape(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(cfg["std"]).reshape(1, 3, 1, 1), persistent=False)

    def forward(self, rgb):
        return self.backbone.forward_intermediates((rgb - self.mean) / self.std,
                                                   indices=(0, 1, 2, 3), intermediates_only=True)


class M2SFormer_RS(nn.Module):
    """RGB in [0,1] to three single-channel forged-positive outputs."""

    def __init__(self, config, imagenet_weights, bpemb_vectors):
        super().__init__()
        self.encoder = PVTEncoder(imagenet_weights)
        self.skip = M2SSkipConnection(**config["skip"])
        skip_channels = config["skip"]["skip_channels"]
        filters = (256, 128, 64)
        self.decoder = nn.ModuleList(
            DGADecoderStage(source, skip_channels, target, config["attention_heads"],
                            config["skip"]["reduction"])
            for source, target in zip((skip_channels, *filters[:-1]), filters, strict=True)
        )
        self.global_prior = nn.Conv2d(skip_channels, 1, 1)
        self.region_head = nn.Conv2d(filters[-1], 1, 1)
        self.edge_head = nn.Conv2d(filters[-1], 1, 1)
        self.difficulty = EdgeAwareDifficulty()
        with open(bpemb_vectors, encoding="utf-8") as stream:
            vectors = json.load(stream)["vectors"]
        embedding = torch.tensor([vectors["easy"], vectors["hard"]], dtype=torch.float32)
        if embedding.shape != (2, 300) or not torch.isfinite(embedding).all():
            raise ValueError("Expected finite 300-dimensional Easy and Hard BPEmb vectors")
        self.register_buffer("difficulty_embeddings", embedding)

    def forward(self, rgb):
        if rgb.ndim != 4 or rgb.shape[1:] != (3, 256, 256):
            raise ValueError(f"M2SFormer_RS expects [B,3,256,256], got {tuple(rgb.shape)}")
        skips = self.skip(self.encoder(rgb))
        feature = skips[-1]
        prior = resize(self.global_prior(feature), rgb.shape[-2:])
        _, hard = self.difficulty(prior)
        text_embedding = self.difficulty_embeddings[hard.long()]
        for stage, skip in zip(self.decoder, reversed(skips[:-1]), strict=True):
            feature = stage(feature, skip, text_embedding)
        return {"region_logits": resize(self.region_head(feature), rgb.shape[-2:]),
                "edge_logits": resize(self.edge_head(feature), rgb.shape[-2:]),
                "global_prior_logits": prior}


class LocalizationLoss(nn.Module):
    def __init__(self, mode="official_three_bce"):
        super().__init__()
        if mode not in ("paper_two_bce", "official_three_bce"):
            raise ValueError(f"Unsupported M2SFormer loss mode {mode}")
        self.mode = mode
        self.register_buffer("sobel", sobel_kernels() / 8, persistent=False)

    @torch.no_grad()
    def edge_target(self, mask):
        with torch.autocast(device_type=mask.device.type, enabled=False):
            padded = F.pad(mask.float(), (1, 1, 1, 1), mode="replicate")
            gradient = F.conv2d(padded, self.sobel.float())
            return (gradient.square().sum(1, keepdim=True).add(1e-6).sqrt() >= .5).float()

    def forward(self, output, mask):
        # The data adapter supplies binary masks; BCE always runs in float32.
        mask = mask.float()
        positives = mask.sum(dim=(2, 3), keepdim=True)
        # The official positive weight is bg/fg. For an all-background image its
        # value has no positive term to weight, so use 1 to avoid large sentinels.
        weight = torch.where(positives > 0, (mask[0, 0].numel() - positives) / positives.clamp_min(1), 1.)
        region = F.binary_cross_entropy_with_logits(output["region_logits"].float(), mask, pos_weight=weight)
        prior = F.binary_cross_entropy_with_logits(output["global_prior_logits"].float(), mask, pos_weight=weight)
        edge = F.binary_cross_entropy_with_logits(output["edge_logits"].float(), self.edge_target(mask))
        total = region + prior + edge if self.mode == "official_three_bce" else region + prior
        return {"loss": total, "region_bce": region, "global_prior_bce": prior, "edge_bce": edge}
