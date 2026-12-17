"""CNN+ViT / FLDCF followed by conditional MIRCD V2 review."""
import torch
from torch import nn

from .fldcf import FLDCF
from .hybridvit_fusion import HybridViTFusion
from .vit_encoder_baseline import HybridViTEncoder


class ScratchFusion(HybridViTFusion):
    def __init__(self, args):
        # Keep the original CNN/ViT fusion forward, without its checkpoint initializer.
        FLDCF.__init__(self, args, from_scratch=True)
        self.vit_encoder = HybridViTEncoder()
        self.fusion = nn.Conv2d(1024, 512, 1)

    def train(self, mode=True):
        return nn.Module.train(self, mode)


class FLDCFFirstCascade(nn.Module):
    review_threshold = .99999

    def __init__(self, primary, reviewer):
        super().__init__()
        self.primary = primary
        self.reviewer = reviewer

    @torch.inference_mode()
    def forward(self, image):
        if self.training:
            raise RuntimeError("Use eval() before cascade inference")
        mask, primary_logits = self.primary(image)
        primary_fake = primary_logits[:, 0] >= primary_logits[:, 1]
        review = ~primary_fake
        probability = torch.full(primary_fake.shape, float("nan"), dtype=torch.float64, device=image.device)
        if review.any():
            secondary = self.reviewer(image[review], mask[review])
            probability[review] = secondary.double().softmax(1)[:, 0]
        final_fake = primary_fake | (review & (probability >= self.review_threshold))
        return mask, primary_logits, probability, final_fake
