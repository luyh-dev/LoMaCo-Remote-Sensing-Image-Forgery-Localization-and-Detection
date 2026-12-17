"""Optional high-resolution refinement for the RS-TOR ScratchFusion localizer."""

import torch
from torch import nn
from torch.nn import functional as F

from .scratch_cascade import ScratchFusion


def conv_block(in_channels, out_channels, kernel=3, stride=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel, stride=stride,
                  padding=kernel // 2, bias=False),
        nn.BatchNorm2d(out_channels),
        nn.SiLU(inplace=True),
    )


def align(x, size):
    if x.shape[-2:] == size:
        return x
    return F.interpolate(x, size=size, mode='bilinear', align_corners=False)


class WindowAttention(nn.Module):
    def __init__(self, channels, window, heads):
        super().__init__()
        if channels % heads:
            raise ValueError('Attention channels must be divisible by the head count')
        self.window = window
        self.heads = heads
        self.norm = nn.LayerNorm(channels)
        self.qkv = nn.Linear(channels, 3 * channels)
        self.output = nn.Linear(channels, channels)

    def forward(self, x):
        b, c, h, w = x.shape
        s = self.window
        ph, pw = (-h) % s, (-w) % s
        gh, gw = (h + ph) // s, (w + pw) // s
        padded = F.pad(x, (0, pw, 0, ph)) if ph or pw else x
        windows = padded.reshape(b, c, gh, s, gw, s).permute(0, 2, 4, 3, 5, 1)
        tokens = windows.reshape(b * gh * gw, s * s, c)
        qkv = self.qkv(self.norm(tokens)).reshape(-1, s * s, 3, self.heads, c // self.heads)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        mask = None
        if ph or pw:
            rows = torch.arange(h + ph, device=x.device) < h
            cols = torch.arange(w + pw, device=x.device) < w
            valid = (rows[:, None] & cols[None, :]).reshape(gh, s, gw, s)
            valid = valid.permute(0, 2, 1, 3).reshape(gh * gw, s * s)
            mask = valid.repeat(b, 1)[:, None, None, :]
        attended = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        tokens = self.output(attended.transpose(1, 2).reshape(-1, s * s, c))
        restored = tokens.reshape(b, gh, gw, s, s, c).permute(0, 5, 1, 3, 2, 4)
        return restored.reshape(b, c, h + ph, w + pw)[:, :, :h, :w]


class InformationAggregation(nn.Module):
    """One local attention block with channel gating and separable convolution."""

    def __init__(self, channels, window, heads):
        super().__init__()
        self.attention = WindowAttention(channels, window, heads)
        self.spatial = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1, groups=channels, bias=False),
            conv_block(channels, channels, kernel=1),
        )
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels, max(4, channels // 8), 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(max(4, channels // 8), channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, x):
        attended = x + self.attention(x)
        local = self.spatial(attended)
        return attended + local * self.se(local)


class SemanticEnhancedUnit(nn.Module):
    def __init__(self, reference_channels, lateral_channels):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(reference_channels, reference_channels, 3, padding=1,
                      groups=reference_channels, bias=False),
            nn.SiLU(inplace=True),
            nn.Conv2d(reference_channels, lateral_channels, 1),
            nn.Sigmoid(),
        )

    def forward(self, lateral, reference):
        return lateral * (2 * self.gate(reference))


class TopDownLateral(nn.Module):
    """The C variant uses learned subpixel expansion and local semantic gating."""

    def __init__(self, in_channels, out_channels, reference_channels, semantic):
        super().__init__()
        if semantic:
            self.upsample = nn.Sequential(
                nn.Conv2d(in_channels, in_channels, 3, padding=1, groups=in_channels, bias=False),
                nn.Conv2d(in_channels, out_channels * 4, 1, bias=False),
                nn.PixelShuffle(2),
                nn.BatchNorm2d(out_channels),
                nn.SiLU(inplace=True),
            )
            self.enhance = SemanticEnhancedUnit(reference_channels, out_channels)
        else:
            self.upsample = conv_block(in_channels, out_channels, kernel=1)
            self.enhance = None

    def forward(self, x, reference):
        up = align(self.upsample(x), reference.shape[-2:])
        if self.enhance is not None:
            up = self.enhance(up, reference)
        return up


class HighResolutionBranches(nn.Module):
    def __init__(self, in_channels, fused_channels, widths, windows, heads, semantic):
        super().__init__()
        high, middle, deep = widths
        lateral = 24
        self.high_input = conv_block(in_channels, high, kernel=1) if in_channels != high else nn.Identity()
        self.middle_input = conv_block(high, middle, stride=2)
        self.semantic_input = conv_block(fused_channels, deep, kernel=1)
        self.high_ia, self.middle_ia, self.semantic_ia = (
            InformationAggregation(c, w, h) for c, w, h in zip(widths, windows, heads, strict=True)
        )

        self.high_down = conv_block(high, lateral, stride=2)
        self.middle_down = conv_block(middle, lateral, stride=2)
        self.middle_up = TopDownLateral(middle, lateral, high, semantic)
        self.semantic_up = TopDownLateral(deep, lateral, middle, semantic)
        self.semantic_to_high = TopDownLateral(lateral, lateral, high, semantic)
        self.mix_high = conv_block(high + lateral, high)
        self.mix_middle = conv_block(middle + 2 * lateral, middle)
        self.mix_semantic = conv_block(deep + lateral, deep)
        self.refine = conv_block(high + 2 * lateral, high)

    def forward(self, shared, fused):
        stem = self.high_input(shared)
        high = self.high_ia(stem)
        middle = self.middle_ia(self.middle_input(stem))
        deep = self.semantic_ia(self.semantic_input(fused))

        # Compute all messages from the same branch states before updating any branch.
        high_next = self.mix_high(torch.cat([high, self.middle_up(middle, high)], dim=1))
        middle_next = self.mix_middle(torch.cat([
            middle, align(self.high_down(high), middle.shape[-2:]),
            self.semantic_up(deep, middle),
        ], dim=1))
        deep_next = self.mix_semantic(torch.cat([
            deep, align(self.middle_down(middle), deep.shape[-2:]),
        ], dim=1))

        middle_128 = self.middle_up(middle_next, high_next)
        deep_64 = self.semantic_up(deep_next, middle_next)
        deep_128 = self.semantic_to_high(deep_64, high_next)
        return self.refine(torch.cat([high_next, middle_128, deep_128], dim=1))


class RSHighResolutionLocalizer(ScratchFusion):
    """Keep original checkpoint keys, expose a mask-only forward, and add the 128-scale skip."""

    def __init__(self, args, variant, widths=(64, 96, 128), windows=(4, 4, 4), heads=(4, 4, 4)):
        if variant not in ('A', 'B', 'C'):
            raise ValueError(f'Unknown ablation: {variant}')
        super().__init__(args)
        self.variant = variant
        self.hr = None
        self.decoder_hr = None
        if variant != 'A':
            self.hr = HighResolutionBranches(64, 512, widths, windows, heads, semantic=variant == 'C')
            self.decoder_hr = nn.Sequential(conv_block(widths[0] + 2, 32), nn.Conv2d(32, 2, 1))
            # Start close to the restored decoder and keep a gradient into the added branches.
            nn.init.normal_(self.decoder_hr[-1].weight, std=0.001)
            nn.init.zeros_(self.decoder_hr[-1].bias)

    def forward_mask(self, image):
        # Same stem and encoders as HybridViTFusion.base_forward, exposing the actual shared tensor.
        _, rdn = self.learned(image)
        prior1 = self.handlelern1(torch.cat(rdn[:4], dim=1))
        prior2 = self.handlelern2(torch.cat(rdn[4:8], dim=1))
        x = self.relu(self.bn1(self.conv1(image)))
        x = self.relu(self.bn2(self.conv2(torch.cat([x, prior1], dim=1))))
        shared = self.relu(self.bn3(self.conv3(torch.cat([x, prior2], dim=1))))
        res2 = self.layer1(self.maxpool(shared))
        res4 = self.layer3(self.layer2(res2))
        cnn = self.res5_con1x1(torch.cat([self.layer4(res4), res4], dim=1))
        vit = self.vit_encoder(shared)
        fused = self.fusion(torch.cat([cnn, vit], dim=1))

        # Preserve the original FPM, classifier convolution and boundary refinement blocks.
        mask = self.br1(self.predict1(self.fpm1(fused)))
        mask = self.br5(F.interpolate(mask, size=res2.shape[-2:], mode='bilinear', align_corners=True))
        mask = self.br6(F.interpolate(mask, size=shared.shape[-2:], mode='bilinear', align_corners=True))
        if self.hr is not None:
            hr = self.hr(shared, fused)
            mask = mask + self.decoder_hr(torch.cat([mask, hr], dim=1))
        return self.br7(F.interpolate(mask, size=image.shape[-2:], mode='bilinear', align_corners=True))

    def forward(self, image):
        mask = self.forward_mask(image)
        out = self.res(self.GFF(torch.cat([image, mask.detach()], dim=1)))
        return mask, out
