"""Same-image, shape-preserving reference verification. Class 0 is fake."""
from dataclasses import dataclass, asdict
import math
import numpy as np
from scipy import ndimage
import torch
from torch import nn
from torch.nn import functional as F


@dataclass
class ReferenceConfig:
    tau: float = 0.5
    low_tau: float = 0.0  # zero disables hysteresis
    alpha: float = 0.5
    s_lo: float = 0.5
    s_hi: float = 0.95
    s_floor: float = 0.01
    min_area: int = 1
    stride: int = 8
    min_distance: float = 8.0
    mask_nms_iou: float | None = None  # None preserves legacy checkpoint behavior; select on validation
    calibrated: bool = False

    def __post_init__(self):
        if not (0 < self.tau < 1 and 0 <= self.low_tau < self.tau):
            raise ValueError('Require 0 <= low_tau < tau < 1')
        if not (0 <= self.alpha <= 1 and -1 <= self.s_lo < self.s_hi <= 1):
            raise ValueError('Invalid similarity calibration')
        if self.mask_nms_iou is not None and not 0 <= self.mask_nms_iou <= 1:
            raise ValueError('mask_nms_iou must be in [0,1] or None')
        if self.s_floor <= 0 or self.stride < 1 or self.min_area < 1:
            raise ValueError('Invalid scale/stride/area')


def gaussian(x, sigma=1.0):
    r = math.ceil(3 * sigma)
    t = torch.arange(-r, r + 1, device=x.device, dtype=x.dtype)
    k = torch.exp(-t.square() / (2 * sigma**2))
    k = k / k.sum()
    kernel = (k[:, None] * k[None, :]).expand(x.shape[1], 1, -1, -1)
    return F.conv2d(F.pad(x, (r, r, r, r), mode='replicate'), kernel, groups=x.shape[1])


class RemoteCLIPLayer2(nn.Module):
    def __init__(self, checkpoint):
        super().__init__()
        import open_clip
        model, _, preprocess = open_clip.create_model_and_transforms('RN50')
        model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
        v = model.visual
        self.layers = nn.Sequential(v.conv1, v.bn1, v.act1, v.conv2, v.bn2,
                                    v.act2, v.conv3, v.bn3, v.act3, v.avgpool,
                                    v.layer1, v.layer2)
        norm = preprocess.transforms[-1]
        self.register_buffer('mean', torch.tensor(norm.mean).view(1, 3, 1, 1))
        self.register_buffer('std', torch.tensor(norm.std).view(1, 3, 1, 1))
        self.requires_grad_(False)
        self.eval()

    def train(self, mode=True):
        return super().train(False)

    @torch.no_grad()
    def forward(self, x):
        # No center crop: keep the image/mask coordinate system intact.
        return self.layers((x - self.mean) / self.std)


class ReferenceVerifier(nn.Module):
    def __init__(self, coarse, config=None):
        super().__init__()
        self.config = config or ReferenceConfig()
        self.coarse = coarse.requires_grad_(False).eval()
        self.forensic = nn.Sequential(nn.Conv2d(6, 32, 3, padding=1), nn.ReLU(),
                                     nn.Conv2d(32, 32, 3, stride=2, padding=1), nn.ReLU(),
                                     nn.Conv2d(32, 64, 3, padding=1), nn.ReLU())
        self.mlp = nn.Sequential(nn.Linear(5, 32), nn.ReLU(), nn.Linear(32, 1))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)

    def get_extra_state(self):
        return asdict(self.config)

    def set_extra_state(self, state):
        self.config = ReferenceConfig(**state)

    def train(self, mode=True):
        super().train(mode)
        self.coarse.eval()
        return self

    def candidates(self, p):
        a = p.detach().cpu().numpy()
        seed = a > self.config.tau
        binary = seed
        if self.config.low_tau:
            binary = ndimage.binary_propagation(seed, structure=np.ones((3, 3)), mask=a > self.config.low_tau)
        labels, count = ndimage.label(binary, structure=np.ones((3, 3)))
        result = []
        for k, slices in enumerate(ndimage.find_objects(labels), 1):
            if slices is None:
                continue
            ys, xs = slices
            support = torch.as_tensor(labels[ys, xs] == k, device=p.device)
            area = int(support.sum())
            if area < self.config.min_area:
                continue
            values = p[ys, xs][support]
            result.append(dict(x=xs.start, y=ys.start, w=xs.stop-xs.start,
                               h=ys.stop-ys.start, area=area, mean=float(values.mean()),
                               maximum=float(values.max()), weight=p[ys, xs] * support))
        return sorted(result, key=lambda r: r['mean'], reverse=True), torch.as_tensor(binary, device=p.device)

    @staticmethod
    def masks(region, positions, shape):
        weight = region['weight']
        masks = weight.new_zeros(len(positions), 1, *shape)
        for k, (x, y) in enumerate(positions):
            masks[k, 0, y:y+region['h'], x:x+region['w']] = weight
        return masks

    @staticmethod
    def pool(feature, masks):
        weights = F.interpolate(masks, size=feature.shape[-2:], mode='area')[:, 0]
        return torch.einsum('nhw,chw->nc', weights, feature) / weights.sum((1, 2)).clamp_min(1e-8)[:, None]

    def descriptors(self, clip, image, low, masks):
        avg = self.pool(image, masks)
        std = (self.pool(image.square(), masks) - avg.square()).clamp_min(0).sqrt()
        lavg = self.pool(low, masks)
        lstd = (self.pool(low.square(), masks) - lavg.square()).clamp_min(0).sqrt()
        return F.normalize(self.pool(clip, masks), dim=1), F.normalize(torch.cat((avg, std, lavg, lstd), 1), dim=1)

    @staticmethod
    def translated_mask_iou(support, first, second):
        """Binary support IoU of equal-shape masks translated in full-image coordinates."""
        h, w = support.shape
        x1, y1 = first; x2, y2 = second
        left, top = max(x1, x2), max(y1, y2)
        right, bottom = min(x1+w, x2+w), min(y1+h, y2+h)
        if right <= left or bottom <= top:
            return 0.0
        a = support[top-y1:bottom-y1, left-x1:right-x1]
        b = support[top-y2:bottom-y2, left-x2:right-x2]
        intersection = int(np.logical_and(a, b).sum())
        union = 2 * int(support.sum()) - intersection
        return intersection / union if union else 0.0

    @torch.no_grad()
    def references(self, region, forbidden, clip, image, low):
        H, W = image.shape[-2:]
        h, w = region['h'], region['w']
        support = region['weight'] > 0
        target = self.masks(region, [(region['x'], region['y'])], (H, W))
        gc, gs = self.descriptors(clip, image, low, target)
        visited, scores = set(), []
        def score(positions):
            valid = []
            for x, y in positions:
                if (x,y) in visited or x < 0 or y < 0 or x+w > W or y+h > H:
                    continue
                visited.add((x,y))
                if not (forbidden[y:y+h,x:x+w] & support).any():
                    valid.append((x,y))
            for start in range(0, len(valid), 32):
                pos = valid[start:start+32]
                masks = self.masks(region, pos, (H,W))
                rc, rs = self.descriptors(clip, image, low, masks)
                similarities = self.config.alpha * (rc @ gc[0]) + (1-self.config.alpha) * (rs @ gs[0])
                scores.extend((float(s), x, y) for s,(x,y) in zip(similarities, pos))
        step = self.config.stride
        score([(x,y) for y in range(0,H-h+1,step) for x in range(0,W-w+1,step)])
        seeds = sorted(scores, reverse=True)[:5]
        score([(x+dx,y+dy) for _,x,y in seeds for dy in range(-step+1,step) for dx in range(-step+1,step)])
        chosen = []
        support_cpu = support.cpu().numpy() if self.config.mask_nms_iou is not None else None
        for s,x,y in sorted(scores, reverse=True):
            if s <= self.config.s_lo:
                continue
            if self.config.mask_nms_iou is not None and any(
                self.translated_mask_iou(support_cpu, (x, y), (u, v)) > self.config.mask_nms_iou
                for _, u, v in chosen
            ):
                continue
            if all(math.hypot(x-u,y-v) >= self.config.min_distance for _,u,v in chosen):
                chosen.append((s,x,y))
                if len(chosen) == 5:
                    break
        return chosen

    def forward(self, image, mask_logits, return_details=False):
        p = mask_logits.detach().float().softmax(1)[:, 0]
        image = image.float()
        with torch.no_grad():
            coarse = self.coarse(image)
            low = gaussian(image, 2.0)
        fine = self.forensic(torch.cat((image, image-gaussian(image)), 1))
        deltas, diagnostics = [], []
        for b in range(image.shape[0]):
            regions, forbidden = self.candidates(p[b])
            corrections, records = [], []
            for region in regions:
                refs = self.references(region, forbidden, coarse[b], image[b], low[b])
                record = {k:v for k,v in region.items() if k != 'weight'}
                record['references'] = refs
                records.append(record)
                if len(refs) < 3:
                    continue
                positions = [(region['x'],region['y'])] + [(x,y) for _,x,y in refs]
                masks = self.masks(region, positions, image.shape[-2:])
                z = F.normalize(self.pool(fine[b], masks), dim=1)
                d = torch.quantile(1-z[1:] @ z[0], .5)
                distances = 1-z[1:] @ z[1:].T
                pairs = torch.triu_indices(len(refs),len(refs),1,device=image.device)
                values = distances[pairs[0],pairs[1]]
                mu = torch.quantile(values,.5)
                sigma = 1.4826*torch.quantile((values-mu).abs(),.5)
                anomaly = (d-mu)/sigma.clamp_min(self.config.s_floor)
                rho = sum(min(1.,max(0.,(s-self.config.s_lo)/(self.config.s_hi-self.config.s_lo))) for s,_,_ in refs)/5
                v = torch.stack((d.new_tensor(region['mean']),d,anomaly,d.new_tensor(rho),d.new_tensor(math.log1p(region['area']))))
                corrections.append(rho*self.mlp(v).squeeze(-1))
                record.update(d=float(d.detach()), mu=float(mu.detach()), mad=float((sigma/1.4826).detach()), h=float(self.mlp(v).squeeze(-1).detach()), sigma=float(sigma.detach()), A=float(anomaly.detach()), rho=rho)
                if len(corrections) == 3:
                    break
            # A graph-connected zero also supports batches with no references.
            delta = torch.stack(corrections).mean() if corrections else fine[b].sum()*0 + self.mlp[-1].weight.sum()*0
            deltas.append(delta)
            diagnostics.append(dict(candidate_count=len(regions), candidate_areas=[r['area'] for r in regions], regions=records))
        out = torch.stack(deltas)
        return (out, diagnostics) if return_details else out


def calibrate_scale(sigmas, epsilon=1e-6):
    """Only pass valid-reference sigmas from TRAIN REAL images."""
    values = np.asarray(sigmas, dtype=float)
    if values.size == 0 or not np.isfinite(values).all() or (values < 0).any():
        raise ValueError('Need finite nonnegative train-real reference scales')
    return max(float(np.quantile(values, .1)), epsilon)
